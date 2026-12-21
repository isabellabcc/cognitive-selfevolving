"""Measure changes in the same model's success across cumulative AIME prefixes."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import yaml

from pipeline.common import PipelineError, config_hash, sha256_file, write_json_atomic
from .aime_edit_pilot import (
    ANSWER_PARSER_VERSION, PROMPT_END, batch_lock, check_hashes, collect,
    intact_delimiters, load_json, load_run, read_config, read_csv, response_seed,
    score_answer, verified_block_boundaries,
)
from .batch import batch_directory, new_directory, write_csv


STATES = ("r0", "early", "late")
CONTRASTS = (("early", "r0"), ("late", "early"), ("late", "r0"))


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


def summarize(path):
    manifest, items = load_rollout(path)
    config = manifest["config"]
    expected_items = {r["item_id"]: r for r in items}
    models = {r["id"]: r for r in config["models"]}
    repeat_ids = range(1, config["repeats_per_state"] + 1)
    problems = list(dict.fromkeys(r["problem_id"] for r in items))
    offsets = {(r["problem_id"], r["condition"]): r["block_index"] for r in items}

    with batch_lock(path):
        rows = read_csv(path / "responses.csv")
        observed = {}
        for row in rows:
            item, model = expected_items[row["item_id"]], models[row["model_id"]]
            repeat = int(row["repeat_id"])
            key = row["model_id"], row["problem_id"], row["condition"], repeat
            if (key in observed or repeat not in repeat_ids
                    or any(row[f] != item[f] for f in ("batch_id", "problem_id", "condition", "pair_id"))
                    or row["model_revision"] != model["revision"]
                    or int(row["seed"]) != response_seed(config, model["id"], item, repeat)):
                raise PipelineError(f"Invalid or duplicate rollout response: {key}")
            observed[key] = row
        complete = {k: row for k, row in observed.items() if row["generation_status"] == "completed"}
        rates, effects, macro = [], [], []
        for model in models:
            for pid in problems:
                for state in STATES:
                    records = [complete[model, pid, state, j] for j in repeat_ids if (model, pid, state, j) in complete]
                    scores = Counter(r["parse_status"] for r in records)
                    correct = sum(r["is_correct"] == "1" for r in records)
                    rates.append({
                        "model_id": model, "problem_id": pid, "state": state, "block_index": offsets[pid, state],
                        "planned": len(repeat_ids), "completed": len(records), "correct": correct,
                        "pass_rate": correct / len(records) if records else None,
                        "scored_answers": scores["ok"], "length_cutoffs": scores["length_cutoff"],
                        "other_unscored": len(records) - scores["ok"] - scores["length_cutoff"],
                    })
                for more, less in CONTRASTS:
                    linked = [(complete[model, pid, more, j], complete[model, pid, less, j]) for j in repeat_ids
                              if (model, pid, more, j) in complete and (model, pid, less, j) in complete]
                    differences = [(int(a["is_correct"]) - int(b["is_correct"]), a, b) for a, b in linked]
                    valid = [d for d, a, b in differences if a["parse_status"] == b["parse_status"] == "ok"]
                    effects.append({
                        "model_id": model, "problem_id": pid, "contrast": f"{more}_minus_{less}",
                        "complete_pairs": len(linked), "more_only_correct": sum(d > 0 for d, _, _ in differences),
                        "less_only_correct": sum(d < 0 for d, _, _ in differences),
                        "pass_rate_difference": sum(d for d, _, _ in differences) / len(linked) if linked else None,
                        "both_parsed_pairs": len(valid),
                        "parsed_only_difference": sum(valid) / len(valid) if valid else None,
                    })
            for more, less in CONTRASTS:
                name = f"{more}_minus_{less}"
                differences = [r["pass_rate_difference"] for r in effects
                               if r["model_id"] == model and r["contrast"] == name and r["complete_pairs"] == len(repeat_ids)]
                macro.append({
                    "model_id": model, "contrast": name, "planned_problems": len(problems),
                    "fully_paired_problems": len(differences), "positive_problems": sum(d > 0 for d in differences),
                    "equal_problem_mean_delta": sum(differences) / len(differences) if differences else None,
                })
        write_csv(path / "checkpoint_rates.csv", rates)
        write_csv(path / "checkpoint_effects.csv", effects)
        budget_path = path / "generation_budgets.json"
        write_json_atomic(path / "rollout_summary.json", {
            "batch_id": path.name, "planned": manifest["planned_calls"], "completed": len(complete),
            "generation_errors": len(observed) - len(complete), "problem_level_contrasts": macro,
            "primary_contrast": manifest["primary_contrast"],
            "generation_budgets": load_json(budget_path) if budget_path.exists() else {},
            "scoring_policy": "Format failures and cutoffs count as zero, execution failures are missing.",
            "scope": "A fixed model checkpoint is sampled under all three conditions. Effects are descriptive.",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-batch", default="aime24_editpilot_001")
    parser.add_argument("--run-batch", default="aime24_checkpoint_rollout_002")
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--config", type=Path, default=Path("configs/aime2024_checkpoint_rollout.yaml"))
    run = stages.add_parser("collect")
    run.add_argument("--through-repeat", type=int, help="stop after this many repeats per state")
    stages.add_parser("summarize")
    args = parser.parse_args()
    try:
        source = batch_directory(args.outputs_root, args.source_batch)
        path = batch_directory(args.outputs_root, args.run_batch)
        if args.stage == "prepare":
            prepare(source, path, args.config)
        elif args.stage == "collect":
            collect_rollout(path, args.through_repeat)
        else:
            summarize(path)
    except (PipelineError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
