"""Score stored AIME outputs and report the yield of candidate trajectories."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.common import PipelineError, sha256_file, stable_seed, write_json_atomic
from .aime_base_pilot import batch_lock, planned_tasks, read_batch, read_csv, score_answer
from .batch import write_csv


CANDIDATE_FIELDS = (
    "trajectory_id", "problem_id", "repeat_id", "model_id", "model_revision", "question",
    "raw_completion", "final_text", "prediction", "completion_token_count", "sft_token_count", "sft_fits",
)


def bootstrap_intervals(values, problems, draws, seed):
    """Resample whole problems within each stratum, paired across generators."""
    groups = defaultdict(list)
    for index, problem in enumerate(problems):
        groups[problem["stratum"]].append(index)
    rng = np.random.default_rng(seed)
    sampled = np.concatenate(
        [rng.choice(indices, size=(draws, len(indices)), replace=True) for indices in groups.values()], axis=1,
    )
    estimates = np.asarray(values, dtype=float)[:, sampled].mean(axis=2)
    return np.quantile(estimates, [0.025, 0.975], axis=1).T, np.quantile(
        estimates[0] - estimates[1], [0.025, 0.975],
    ).tolist()


def summarize_batch(path: Path):
    manifest, problems = read_batch(path)
    settings = manifest["config"]["decision"]
    repeats = manifest["config"]["sampling"]["repeats_per_problem"]
    sample_size = len(problems)
    denominator = sample_size * repeats
    models = [m["id"] for m in manifest["config"]["models"]]
    questions = {p["problem_id"]: p["question"] for p in problems}
    gold = json.loads((path / "private" / "scoring_keys.json").read_text(encoding="utf-8"))
    output = path / "generations.csv"
    with batch_lock(path):
        if not output.exists():
            raise PipelineError("Run the generate stage before summarizing")
        observed = read_csv(output)
        rows = {row["trajectory_id"]: row for row in observed}
        tasks = {tid: (model["id"], model["revision"], problem["problem_id"], str(repeat), str(seed))
                 for model, problem, repeat, seed, tid in planned_tasks(manifest, problems)}
        task_fields = ("model_id", "model_revision", "problem_id", "repeat_id", "seed")
        if len(rows) != len(observed) or any(
            tuple(row[field] for field in task_fields) != tasks.get(tid) for tid, row in rows.items()
        ):
            raise PipelineError("generations.csv does not match the frozen task keys")
        changed = 0
        candidates_for_export = []
        for row in observed:
            if row["generation_status"] != "completed":
                continue
            final, prediction, status = score_answer(row["raw_completion"], row["finish_reason"])
            correct = str(int(prediction == gold[row["problem_id"]]))
            changed += row["is_correct"] != correct
            row.update(final_text=final, prediction=prediction, parse_status=status, is_correct=correct)
            if correct == "1" and row["sft_fits"] == "1":
                export = {**row, "question": questions[row["problem_id"]]}
                candidates_for_export.append({field: export[field] for field in CANDIDATE_FIELDS})
        write_csv(path / "candidate_trajectories.csv", candidates_for_export, CANDIDATE_FIELDS)
        results = []
        paired_counts = []
        for model_id in models:
            generated = [row for row in observed if row["model_id"] == model_id]
            completed = [row for row in generated if row["generation_status"] == "completed"]
            correct = [row for row in completed if row["is_correct"] == "1"]
            candidates = [row for row in correct if row["sft_fits"] == "1"]
            token_cost = sum(int(row["completion_token_count"]) for row in completed)
            coverage = len({row["problem_id"] for row in candidates})
            paired_counts.append([
                sum(row["problem_id"] == problem["problem_id"] for row in correct) / repeats
                for problem in problems
            ])
            results.append({
                "model_id": model_id, "planned": denominator, "completed": len(completed),
                "generation_errors": len(generated) - len(completed), "not_attempted": denominator - len(generated),
                "correct": len(correct), "correct_rate": len(correct) / denominator,
                "wrong": sum(row["parse_status"] == "ok" and row["is_correct"] == "0" for row in completed),
                "format_failures": sum(row["parse_status"] != "ok" for row in completed),
                "length_cutoffs": sum(row["finish_reason"] == "length" for row in completed),
                "length_without_submitted_answer": sum(
                    row["finish_reason"] == "length" and row["parse_status"] != "ok" for row in completed
                ),
                "correct_but_over_sft_budget": sum(
                    int(row["sft_token_count"]) > settings["max_sft_sequence_length"] for row in correct
                ),
                "candidate_trajectories": len(candidates), "candidate_problems": coverage, "sampled_problems": sample_size,
                "generation_tokens": token_cost, "tokens_per_candidate": token_cost / len(candidates) if candidates else None,
                "passes_gate": (coverage >= settings["min_usable_problems"]
                                and len(candidates) >= settings["min_usable_trajectories"]),
            })
        complete = all(row["completed"] == denominator for row in results)
        paired_ci = None
        if complete:
            intervals, paired_ci = bootstrap_intervals(
                paired_counts, problems, settings["bootstrap_draws"], stable_seed(path.name, "bootstrap"),
            )
        for index, row in enumerate(results):
            row["correct_rate_ci_low"] = float(intervals[index][0]) if complete else None
            row["correct_rate_ci_high"] = float(intervals[index][1]) if complete else None
        retry_models = [row["model_id"] for row in results
                        if row["length_without_submitted_answer"] / denominator >= settings["retry_length_fraction"]]
        model_rank = sorted(
            (row for row in results if row["passes_gate"]),
            key=lambda row: (-row["candidate_problems"], row["tokens_per_candidate"]),
        )
        selected = None
        if not complete:
            status = "pending_generation"
        elif model_rank:
            best = model_rank[0]
            tied = [row["model_id"] for row in model_rank if
                    (row["candidate_problems"], row["tokens_per_candidate"]) ==
                    (best["candidate_problems"], best["tokens_per_candidate"])]
            status = "selected" if len(tied) == 1 else "tied"
            selected = best["model_id"] if status == "selected" else None
        else:
            status = "assess_longer_budget" if retry_models else "use_easier_training_pool"
        write_csv(path / "generator_yield.csv", results)
        write_json_atomic(path / "generator_decision.json", {
            "batch_id": path.name, "status": status, "selected_model": selected,
            "ranked_passing_models": [row["model_id"] for row in model_rank],
            "assess_length_retry_for": retry_models,
            "paired_correct_rate_ci": {"order": models, "first_minus_second_95": paired_ci},
            "thresholds": settings, "changed_answer_scores": changed,
            "selection_basis": "Correct final answer and SFT sequence fit. Edit suitability is assessed during pair preparation.",
            "generations_sha256": sha256_file(output),
        })
