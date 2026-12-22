"""Measure changes in the same model's success across cumulative AIME prefixes."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import yaml

from pipeline.common import PipelineError, config_hash, sha256_file, write_json_atomic
from .aime_edit_pilot import (
    ANSWER_PARSER_VERSION, PROMPT_END, RESPONSE_FIELDS, batch_lock, check_hashes, collect,
    intact_delimiters, load_json, load_run, read_config, read_csv, response_seed,
    score_answer, verified_block_boundaries,
)
from .batch import batch_directory, new_directory, write_csv


STATES = ("r0", "early", "late")
CONTRASTS = (("early", "r0"), ("late", "early"), ("late", "r0"))
PERTURBED_LATE = "late_perturbed"


def prepare(source, destination, config_path):
    source_manifest = load_json(source / "manifest.json")
    if source_manifest["batch_id"] != source.name:
        raise PipelineError("Source directory does not match its manifest")
    check_hashes(source, source_manifest["file_hashes"])
    config = read_config(config_path)
    repeats = config["repeats_per_state"]
    if not isinstance(repeats, int) or repeats < 1:
        raise PipelineError("repeats_per_state must be a positive integer")
    if any("context_window" in model and (
        type(model["context_window"]) is not int or model["context_window"] <= 0
    ) for model in config["models"]):
        raise PipelineError("The configured model context window must be a positive integer")

    trajectory_path = source / "trajectories.csv"
    if not trajectory_path.exists():
        trajectory_path = source / "review_queue.csv"
    trajectories = {r["trajectory_id"]: r for r in read_csv(trajectory_path)}
    blocks = read_csv(source / "blocks.csv")
    boundaries = verified_block_boundaries(blocks, trajectories)
    block_by_id = {b["block_id"]: b for b in blocks}
    source_keys = load_json(source / "private" / "scoring_keys.json")["answers_by_item_id"]
    answers = {}
    for row in read_csv(source / "items.csv"):
        answer = source_keys[row["item_id"]]
        if answers.setdefault(row["problem_id"], answer) != answer:
            raise PipelineError(f"Inconsistent scoring keys for {row['problem_id']}")

    plan, items, keys, seen = [], [], {}, set()
    for check in config["checkpoints"]:
        low, high = (block_by_id[check[state]] for state in ("early", "late"))
        tid = low["trajectory_id"]
        pid = low["problem_id"]
        if pid in seen or high["trajectory_id"] != tid:
            raise PipelineError(f"Use one trajectory with two checkpoints per problem: {pid}")
        seen.add(pid)
        row = trajectories[tid]
        raw, question, answer = row["raw_completion"], row["question"], answers[pid]
        early, late = int(low["span_end"]), int(high["span_end"])
        cutoff = min(int(row[k]) for k in ("near_answer_start", "explicit_answer_start"))
        if (not 0 < early < late <= cutoff or not {early, late} <= boundaries.get(tid, set())
                or not isinstance(answer, int) or not 0 <= answer <= 999
                or score_answer(raw, "eos")[1] != answer):
            raise PipelineError(f"Invalid or answer-exposed checkpoint for {pid}")
        if (any(not intact_delimiters(raw[:end]) for end in (early, late))
                or re.search(rf"(?<![0-9])0*{answer}(?![0-9])", raw[:late])):
            raise PipelineError(f"Broken formatting or answer literal in the prefix for {pid}")
        plan.append({
            "problem_id": pid, "trajectory_id": tid, "early_block": low["block_id"], "late_block": high["block_id"],
            "early_prefix_end": early, "late_prefix_end": late, "near_answer_start": cutoff,
            "early_state": low["description"], "late_state": high["description"],
            "incremental_reasoning": raw[early:late],
        })
        for state, end, index in (("r0", 0, 0), ("early", early, low["block_index"]), ("late", late, high["block_index"])):
            item_id = f"{pid}-{state}"
            items.append({
                "batch_id": destination.name, "item_id": item_id, "problem_id": pid, "trajectory_id": tid,
                "pair_id": pid, "condition": state, "block_index": index, "prefix_char_count": end,
                "prompt": f"Question:\n{question}\nPartial reasoning:\n{raw[:end]}{PROMPT_END}",
            })
            keys[item_id] = answer
    if not plan:
        raise PipelineError("The rollout requires at least one original problem")

    with new_directory(destination) as stage:
        (stage / "private").mkdir()
        write_csv(stage / "checkpoints.csv", plan)
        write_csv(stage / "items.csv", items)
        write_json_atomic(stage / "private" / "scoring_keys.json", keys)
        frozen_files = ("checkpoints.csv", "items.csv", "private/scoring_keys.json")
        write_json_atomic(stage / "run_manifest.json", {
            "batch_id": destination.name, "source_batch_id": source.name,
            "source_manifest_sha256": sha256_file(source / "manifest.json"),
            "study": "aime_checkpoint_rollout", "answer_parser_version": ANSWER_PARSER_VERSION,
            "config": config, "config_sha256": config_hash(config),
            "original_problems": len(plan), "planned_calls": len(items) * len(config["models"]) * repeats,
            "seed_pairing": "Each model uses the same seed for the three states of a problem within a repeat.",
            "primary_contrast": "late_minus_r0",
            "file_hashes": {name: sha256_file(stage / name) for name in frozen_files},
        })
    print(destination)


def load_rollout(path):
    manifest, items = load_run(path)
    if manifest.get("study") != "aime_checkpoint_rollout":
        raise PipelineError(f"Not a checkpoint rollout batch: {path}")
    if manifest.get("answer_parser_version") != ANSWER_PARSER_VERSION:
        raise PipelineError("The answer parser version differs from the frozen rollout")
    return manifest, items


def collect_rollout(path, through_repeat=None, **kwargs):
    manifest, _ = load_rollout(path)
    planned = manifest["config"]["repeats_per_state"]
    through = planned if through_repeat is None else through_repeat
    if not 1 <= through <= planned:
        raise PipelineError(f"Collect through a repeat between 1 and {planned}")
    collect(path, rollout_repeats=tuple(range(1, through + 1)), **kwargs)


def validate_response(row, item, model, config, repeat_ids):
    repeat = int(row["repeat_id"])
    if (repeat not in repeat_ids or row["panel_slot"] != model["slot"]
            or any(row[f] != item[f] for f in ("batch_id", "problem_id", "condition", "pair_id"))
            or row["model_revision"] != model["revision"]
            or int(row["seed"]) != response_seed(config, model["id"], item, repeat)):
        raise PipelineError(f"Invalid rollout response: {model['id']} {item['item_id']} repeat {repeat}")
    return repeat


def reuse_rollouts(path, previous):
    new, items = load_rollout(path)
    old, old_items = load_rollout(previous)
    current = new["config"]
    previous_config = old["config"]
    if path == previous or any(current[k] != previous_config[k] for k in ("seed", "sampling", "runtime")):
        raise PipelineError("Reuse requires a different batch with identical sampling, seed and runtime")
    old_keys = load_json(previous / "private" / "scoring_keys.json")
    keys = load_json(path / "private" / "scoring_keys.json")
    old_items_by_id = {i["item_id"]: i for i in old_items}
    if keys != old_keys or len(items) != len(old_items) or any(
        {**item, "batch_id": previous.name} != old_items_by_id.get(item["item_id"]) for item in items
    ):
        raise PipelineError("Reuse requires identical rollout prompts, states and scoring keys")

    old_models = {m["id"]: m for m in previous_config["models"]}
    shared = {m["id"]: m for m in current["models"] if m == old_models.get(m["id"])}
    allowed_repeats = range(1, min(current["repeats_per_state"], previous_config["repeats_per_state"]) + 1)
    with batch_lock(previous):
        source = previous / "responses.csv"
        source_hash = sha256_file(source)
        rows = read_csv(source)
        budgets = load_json(previous / "generation_budgets.json")
    reused = {}
    for row in rows:
        model = shared.get(row["model_id"])
        if model is None or row["generation_status"] != "completed" or int(row["repeat_id"]) not in allowed_repeats:
            continue
        item = old_items_by_id[row["item_id"]]
        repeat = validate_response(row, item, model, current, allowed_repeats)
        key = model["id"], item["item_id"], repeat
        budget = budgets.get(model["id"])
        if (key in reused or budget is None or budget["model_revision"] != model["revision"]
                or budget["requested_new_tokens"] != current["sampling"]["max_new_tokens"]):
            raise PipelineError(f"Source response is duplicated or lacks the frozen budget: {key}")
        reused[key] = {**row, "batch_id": path.name}
    if not reused:
        raise PipelineError("No completed responses match the new frozen rollout")
    counts = Counter(model for model, _, _ in reused)
    with batch_lock(path):
        if (path / "responses.csv").exists():
            raise PipelineError("Reuse must run before collection begins")
        write_json_atomic(path / "generation_budgets.json", {model: budgets[model] for model in counts})
        write_json_atomic(path / "reuse_manifest.json", {
            "batch_id": path.name, "previous_batch": previous.name, "source_responses_sha256": source_hash,
            "reused_counts_by_model": dict(counts),
        })
        write_csv(path / "responses.csv", reused.values(), RESPONSE_FIELDS)
    print(f"Reused {len(reused)} rollout responses")


def paired_response_metrics(linked):
    deltas = [(int(more["is_correct"]) - int(less["is_correct"]), more, less) for more, less in linked]
    parsed = [d for d, a, b in deltas if a["parse_status"] == b["parse_status"] == "ok"]
    both_finish = [d for d, a, b in deltas if "length_cutoff" not in (a["parse_status"], b["parse_status"])]
    total = sum(d for d, _, _ in deltas)
    n = len(deltas)
    more_cutoffs = sum(a["parse_status"] == "length_cutoff" for _, a, _ in deltas)
    less_cutoffs = sum(b["parse_status"] == "length_cutoff" for _, _, b in deltas)
    return {
        "complete_pairs": n,
        "more_only_correct": sum(d > 0 for d, _, _ in deltas),
        "less_only_correct": sum(d < 0 for d, _, _ in deltas),
        "pass_rate_difference": total / n if n else None,
        "more_length_cutoffs": more_cutoffs,
        "less_length_cutoffs": less_cutoffs,
        "both_not_cutoff_pairs": len(both_finish),
        "not_cutoff_difference": sum(both_finish) / len(both_finish) if both_finish else None,
        "cutoff_sensitivity_lower": (total - less_cutoffs) / n if n else None,
        "cutoff_sensitivity_upper": (total + more_cutoffs) / n if n else None,
        "both_parsed_pairs": len(parsed),
        "parsed_only_difference": sum(parsed) / len(parsed) if parsed else None,
    }


def summarize(path):
    manifest, items = load_rollout(path)
    config = manifest["config"]
    expected_items = {r["item_id"]: r for r in items}
    models = {r["id"]: r for r in config["models"]}
    repeat_ids = range(1, config["repeats_per_state"] + 1)
    problems = list(dict.fromkeys(r["problem_id"] for r in items))
    by_state = {(r["problem_id"], r["condition"]): r for r in items}
    report_items = config.get("report_item_ids_by_slot", {})
    collect_items = config.get("collect_item_ids_by_slot", {})
    perturbations = config.get("late_perturbations", {})
    contrasts = CONTRASTS + (((PERTURBED_LATE, "late"),) if perturbations else ())
    states = STATES + ((PERTURBED_LATE,) if perturbations else ())

    with batch_lock(path):
        response_path = path / "responses.csv"
        rows = read_csv(response_path) if response_path.exists() else []
        observed = {}
        for row in rows:
            item, model = expected_items[row["item_id"]], models[row["model_id"]]
            repeat = validate_response(row, item, model, config, repeat_ids)
            if row["item_id"] not in report_items.get(model["slot"], expected_items):
                raise PipelineError(f"Unexpected rollout response for {row['model_id']} {row['item_id']}")
            key = row["model_id"], row["problem_id"], row["condition"], repeat
            if key in observed:
                raise PipelineError(f"Duplicate rollout response: {key}")
            observed[key] = row
        complete = {k: row for k, row in observed.items() if row["generation_status"] == "completed"}
        rates, effects, macro = [], [], []
        perturbation_pairs = []
        for model, spec in models.items():
            selected = report_items.get(spec["slot"], expected_items)
            for pid in problems:
                scheduled = {state: by_state[pid, state] for state in states
                             if (pid, state) in by_state and by_state[pid, state]["item_id"] in selected}
                for state, item in scheduled.items():
                    records = [complete[model, pid, state, j] for j in repeat_ids if (model, pid, state, j) in complete]
                    scores = Counter(r["parse_status"] for r in records)
                    correct = sum(r["is_correct"] == "1" for r in records)
                    not_cutoff = len(records) - scores["length_cutoff"]
                    rates.append({
                        "model_id": model, "problem_id": pid, "state": state, "block_index": item["block_index"],
                        "planned": len(repeat_ids), "completed": len(records), "correct": correct,
                        "pass_rate": correct / len(records) if records else None,
                        "not_cutoff_responses": not_cutoff,
                        "pass_rate_without_cutoffs": correct / not_cutoff if not_cutoff else None,
                        "scored_answers": scores["ok"], "length_cutoffs": scores["length_cutoff"],
                        "other_unscored": len(records) - scores["ok"] - scores["length_cutoff"],
                    })
                for more, less in contrasts:
                    if more not in scheduled or less not in scheduled:
                        continue
                    linked = [(complete[model, pid, more, j], complete[model, pid, less, j]) for j in repeat_ids
                              if (model, pid, more, j) in complete and (model, pid, less, j) in complete]
                    effects.append({
                        "model_id": model, "problem_id": pid, "contrast": f"{more}_minus_{less}",
                        **paired_response_metrics(linked),
                    })
                    if more == PERTURBED_LATE:
                        expected = perturbations[pid]["result_if_used"]
                        for repeat in repeat_ids:
                            clean = observed.get((model, pid, less, repeat), {})
                            edited = observed.get((model, pid, more, repeat), {})
                            matches = (int(edited["prediction"] == str(expected))
                                       if edited.get("parse_status") == "ok" else None)
                            perturbation_pairs.append({
                                "model_id": model, "problem_id": pid, "repeat_id": repeat,
                                "seed": response_seed(config, model, scheduled[less], repeat),
                                "clean_prediction": clean.get("prediction"), "edited_prediction": edited.get("prediction"),
                                "clean_generation_status": clean.get("generation_status"),
                                "edited_generation_status": edited.get("generation_status"),
                                "clean_parse_status": clean.get("parse_status"), "edited_parse_status": edited.get("parse_status"),
                                "result_if_used": expected, "matches_edited_result": matches,
                            })
            for more, less in contrasts:
                name = f"{more}_minus_{less}"
                planned = [r for r in effects if r["model_id"] == model and r["contrast"] == name]
                if not planned:
                    continue
                full = [r for r in planned if r["complete_pairs"] == len(repeat_ids)]
                differences = [r["pass_rate_difference"] for r in full]
                macro.append({
                    "model_id": model, "contrast": name, "planned_problems": len(planned),
                    "fully_paired_problems": len(differences), "positive_problems": sum(d > 0 for d in differences),
                    "equal_problem_mean_delta": sum(differences) / len(differences) if differences else None,
                    "cutoff_sensitivity_lower": sum(r["cutoff_sensitivity_lower"] for r in full) / len(full) if full else None,
                    "cutoff_sensitivity_upper": sum(r["cutoff_sensitivity_upper"] for r in full) / len(full) if full else None,
                })
        write_csv(path / "checkpoint_rates.csv", rates)
        write_csv(path / "checkpoint_effects.csv", effects)
        if perturbation_pairs:
            write_csv(path / "perturbation_pairs.csv", perturbation_pairs)
        budget_path = path / "generation_budgets.json"
        budgets = {**manifest.get("reused_generation_budgets", {}),
                   **(load_json(budget_path) if budget_path.exists() else {})}
        report = {
            "batch_id": path.name, "planned": manifest["planned_calls"], "completed": len(complete),
            "generation_errors": len(observed) - len(complete), "problem_level_contrasts": macro,
            "primary_contrast": manifest["primary_contrast"],
            "generation_budgets": budgets,
            "scoring_policy": "Format failures and cutoffs count as zero, execution failures are missing.",
            "cutoff_sensitivity": "Bounds let each length-cutoff response resolve as either correct or incorrect. "
                                  "The non-cutoff comparison is descriptive and conditions on both outputs completing.",
            "scope": "A fixed model checkpoint is sampled under all three conditions. Effects are descriptive.",
        }
        if perturbations:
            required = {(model, item_id, repeat) for model, spec in models.items()
                        for item_id in collect_items[spec["slot"]] for repeat in repeat_ids}
            completed_items = {(row["model_id"], row["item_id"], int(row["repeat_id"])) for row in complete.values()}
            report.update(required_calls=len(required), required_completed=len(required & completed_items),
                          reused_response_counts=manifest["reused_response_counts"], late_perturbations=perturbations)
        write_json_atomic(path / "rollout_summary.json", report)
        return report


def main(*, default_run_batch="aime24_checkpoint_rollout_002",
         default_config=Path("configs/aime2024_checkpoint_rollout.yaml")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-batch", default="aime24_editpilot_001")
    parser.add_argument("--run-batch", default=default_run_batch)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--config", type=Path, default=default_config)
    run = stages.add_parser("collect")
    run.add_argument("--through-repeat", type=int, help="stop after this many repeats per state")
    reuse = stages.add_parser("reuse", help="reuse earlier responses with identical frozen tasks")
    reuse.add_argument("--from-run", required=True)
    stages.add_parser("summarize")
    args = parser.parse_args()
    try:
        source = batch_directory(args.outputs_root, args.source_batch)
        path = batch_directory(args.outputs_root, args.run_batch)
        if args.stage == "prepare":
            prepare(source, path, args.config)
        elif args.stage == "collect":
            collect_rollout(path, args.through_repeat)
        elif args.stage == "reuse":
            reuse_rollouts(path, batch_directory(args.outputs_root, args.from_run))
        else:
            summarize(path)
    except (PipelineError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
