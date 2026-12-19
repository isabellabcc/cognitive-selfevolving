"""Summarize generator yield after independent review of editable spans."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.common import PipelineError, sha256_file, stable_seed, write_json_atomic
from .aime_base_pilot import batch_lock, planned_tasks, read_batch, read_csv
from .batch import write_csv


REVIEW_FIELDS = (
    "trajectory_id", "problem_id", "question", "raw_completion",
    "reviewer_id", "editable", "span_start", "span_end", "notes",
)


def read_reviews(review_paths, eligible):
    reviews = defaultdict(dict)
    for review_path in review_paths:
        for row in read_csv(review_path):
            tid = row["trajectory_id"]
            reviewer = row["reviewer_id"].strip()
            decision = row["editable"].strip().lower()
            if not reviewer and not decision:
                continue
            if (tid not in eligible or not reviewer or not row["notes"].strip()
                    or decision not in {"yes", "no"} or reviewer in reviews[tid]
                    or len(reviews[tid]) >= 2):
                raise PipelineError(f"Invalid or duplicate review for {tid}")
            span = None
            if decision == "yes":
                start, end = int(row["span_start"]), int(row["span_end"])
                raw = eligible[tid]["raw_completion"]
                if not 0 <= start < end <= len(raw) or not raw[start:end].strip():
                    raise PipelineError(f"Review span is outside the original completion for {tid}")
                span = (start, end)
            reviews[tid][reviewer] = span
    return reviews


def review_status(review):
    if len(review) < 2:
        return "pending"
    first, second = review.values()
    if first is None and second is None:
        return "rejected"
    if first is not None and first == second:
        return "usable"
    return "disagreement"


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


def summarize_batch(path: Path, review_paths=()):
    manifest, problems = read_batch(path)
    settings = manifest["config"]["decision"]
    repeats = manifest["config"]["sampling"]["repeats_per_problem"]
    sample_size = len(problems)
    denominator = sample_size * repeats
    models = [m["id"] for m in manifest["config"]["models"]]
    questions = {p["problem_id"]: p["question"] for p in problems}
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
        eligible = {tid: row for tid, row in rows.items()
                    if row["generation_status"] == "completed" and row["is_correct"] == "1" and row["sft_fits"] == "1"}
        reviews = read_reviews(review_paths, eligible)
        statuses = {tid: review_status(reviews[tid]) for tid in eligible}
        queue = [
            {**row, "question": questions[row["problem_id"]]}
            for tid, row in eligible.items() if statuses[tid] in {"pending", "disagreement"}
        ]
        with_review = [{key: row.get(key, "") for key in REVIEW_FIELDS} for row in queue]
        write_csv(path / "review_queue.csv", with_review, REVIEW_FIELDS)

        results = []
        paired_counts = []
        for model_id in models:
            generated = [row for row in observed if row["model_id"] == model_id]
            completed = [row for row in generated if row["generation_status"] == "completed"]
            correct = [row for row in completed if row["is_correct"] == "1"]
            candidates = [row for row in correct if row["sft_fits"] == "1"]
            usable = [row for row in candidates if statuses[row["trajectory_id"]] == "usable"]
            token_cost = sum(int(row["completion_token_count"]) for row in completed)
            coverage = len({row["problem_id"] for row in usable})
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
                "review_candidates": len(candidates),
                "review_pending_or_disputed": sum(statuses[row["trajectory_id"]] in {"pending", "disagreement"}
                                                  for row in candidates),
                "usable_trajectories": len(usable), "usable_problems": coverage, "sampled_problems": sample_size,
                "generation_tokens": token_cost, "tokens_per_usable": token_cost / len(usable) if usable else None,
                "passes_gate": (coverage >= settings["min_usable_problems"]
                                and len(usable) >= settings["min_usable_trajectories"]),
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
            key=lambda row: (-row["usable_problems"], row["tokens_per_usable"]),
        )
        selected = None
        if not complete:
            status = "pending_generation"
        elif queue:
            status = "pending_review"
        elif model_rank:
            best = model_rank[0]
            tied = [row["model_id"] for row in model_rank if
                    (row["usable_problems"], row["tokens_per_usable"]) ==
                    (best["usable_problems"], best["tokens_per_usable"])]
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
            "review_status": statuses, "thresholds": settings,
            "generations_sha256": sha256_file(output),
            "reviews_sha256": {str(p.resolve()): sha256_file(p) for p in review_paths},
        })
