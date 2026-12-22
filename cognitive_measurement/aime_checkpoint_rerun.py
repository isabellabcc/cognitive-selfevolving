"""Rerun R1 continuations and pair two late-prefix perturbations with their controls."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path
from shutil import copyfile

from pipeline.common import PipelineError, config_hash, sha256_file, write_json_atomic

from .aime_checkpoint_rollout import PERTURBED_LATE, STATES, collect_rollout, load_rollout, summarize, validate_response
from .aime_checkpoint_validity import CHANGED_VALUE, ORIGINAL_VALUE, R1, perturb
from .aime_edit_pilot import DEEPSEEK_PREFILL, RESPONSE_FIELDS, load_json, read_csv, split_reasoning_prompt
from .batch import batch_directory, new_directory, write_csv


ROUND = "r1_prefill_and_late_perturbations"
DEFAULT_COMPARISON = "phi"
RETIRED_MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
PERTURBATIONS = {
    "aime-2024-I-01": {"original": ORIGINAL_VALUE, "replacement": CHANGED_VALUE, "result_if_used": 214},
    "aime-2024-II-04": {"original": "Thus, x = 2^(-7/24)",
                        "replacement": "Thus, x = 2^(-5/24)", "result_if_used": 91},
}


def reusable_responses(path, config, items, keys):
    manifest, old_items = load_rollout(path)
    previous = manifest["config"]
    if any(previous[name] != config[name] for name in ("seed", "sampling", "runtime")):
        raise PipelineError(f"Sampling, seed or runtime differ in reuse batch {path}")

    old_models = {model["id"]: model for model in previous["models"]}
    models = {model["id"]: model for model in config["models"] if model == old_models.get(model["id"])}
    old_items = {row["item_id"]: row for row in old_items}
    old_keys = load_json(path / "private" / "scoring_keys.json")
    budgets = load_json(path / "generation_budgets.json")
    response_path = path / "responses.csv"
    source_hash = sha256_file(response_path)
    repeats = range(1, min(config["repeats_per_state"], previous["repeats_per_state"]) + 1)
    requested = config["sampling"]["max_new_tokens"]
    reused = {}
    for row in read_csv(response_path):
        model = models.get(row["model_id"])
        item = items.get(row["item_id"])
        if model is None or item is None or row["generation_status"] != "completed":
            continue
        if model["slot"] == R1 and item["condition"] != "r0":
            continue
        if int(row["repeat_id"]) not in repeats:
            continue
        old_item = old_items.get(row["item_id"])
        if old_item != {**item, "batch_id": path.name} or old_keys.get(row["item_id"]) != keys[row["item_id"]]:
            continue
        budget = budgets.get(model["id"], {})
        if (budget.get("model_revision") != model["revision"]
                or budget.get("context_window") != model.get("context_window")
                or budget.get("requested_new_tokens") != requested or budget.get("effective_max_new_tokens") != requested):
            continue
        repeat = validate_response(row, old_item, model, previous, repeats)
        key = row["model_id"], row["item_id"], repeat
        if key in reused:
            raise PipelineError(f"Duplicate archived response {key} in {path}")
        reused[key] = {**row, "batch_id": item["batch_id"]}
    if sha256_file(response_path) != source_hash:
        raise PipelineError(f"Archived responses changed while preparing the rerun: {path}")
    return reused, budgets, source_hash


def prepare(source, destination, comparison_slot=DEFAULT_COMPARISON, archives=()):
    parent, rows = load_rollout(source)
    source_config = {**parent["config"], "models": [model for model in parent["config"]["models"]
                                                 if model["id"] != RETIRED_MODEL]}
    repeats = source_config["repeats_per_state"]
    panel = {model["slot"]: model for model in source_config["models"]}
    if comparison_slot == R1 or comparison_slot not in panel or R1 not in panel:
        raise PipelineError("Choose a comparison slot from the frozen panel alongside deepseek_distill")
    if panel[R1]["prompt_style"] != "chat" or any("context_window" not in panel[s] for s in (R1, comparison_slot)):
        raise PipelineError("Expected the original R1 chat setup and frozen context windows for both models")

    base_items = {r["item_id"]: {**r, "batch_id": destination.name} for r in rows if r["condition"] in STATES}
    for item in base_items.values():
        _, prefix = split_reasoning_prompt(item["prompt"])
        if int(item["prefix_char_count"]) != len(prefix) or bool(prefix) != (item["condition"] != "r0"):
            raise PipelineError(f"The frozen prefix length does not match {item['item_id']}")
    source_keys = load_json(source / "private" / "scoring_keys.json")
    keys = {item_id: source_keys[item_id] for item_id in base_items}
    variants = {}
    clean_ids = []
    for pid, edit in PERTURBATIONS.items():
        clean_id = f"{pid}-late"
        edited_id = f"{pid}-{PERTURBED_LATE}"
        variants[edited_id] = perturb(base_items[clean_id], edit["original"], edit["replacement"],
                                      item_id=edited_id, condition=PERTURBED_LATE)
        keys[edited_id] = keys[clean_id]
        clean_ids.append(clean_id)

    reused, provenance, reused_budgets = {}, [], {}
    for path in dict.fromkeys(archives):
        previous, budgets, source_hash = reusable_responses(path, source_config, base_items, keys)
        added = {key: row for key, row in previous.items() if key not in reused}
        if added:
            reused.update(added)
            for model_id, _, _ in added:
                reused_budgets.setdefault(model_id, budgets[model_id])
            provenance.append({"batch_id": path.name, "responses_sha256": source_hash,
                               "counts_by_slot": dict(Counter(r["panel_slot"] for r in added.values()))})

    by_slot = {slot: set() for slot in panel}
    for row in reused.values():
        by_slot[row["panel_slot"]].add(row["item_id"])
    collect_items = {slot: [] for slot in panel}
    collect_items[R1] = [*base_items, *variants]
    collect_items[comparison_slot] = [*clean_ids, *variants]
    report_items = {slot: sorted(by_slot[slot].union(item_ids)) for slot, item_ids in collect_items.items()
                    if by_slot[slot] or item_ids}
    models = [{**model, "prompt_style": DEEPSEEK_PREFILL} if slot == R1 else model
              for slot, model in panel.items() if slot in report_items]
    config = {**source_config, "models": models, "comparison_slot": comparison_slot,
              "collect_item_ids_by_slot": {slot: collect_items[slot] for slot in report_items},
              "report_item_ids_by_slot": report_items, "late_perturbations": PERTURBATIONS,
              "reused_effective_max_new_tokens_by_slot": {
                  model["slot"]: reused_budgets[model["id"]]["effective_max_new_tokens"]
                  for model in models if model["id"] in reused_budgets
              }}
    with new_directory(destination) as stage:
        (stage / "private").mkdir()
        copyfile(source / "checkpoints.csv", stage / "checkpoints.csv")
        write_csv(stage / "items.csv", [*base_items.values(), *variants.values()])
        write_json_atomic(stage / "private" / "scoring_keys.json", keys)
        if reused:
            write_csv(stage / "responses.csv", reused.values(), RESPONSE_FIELDS)
        frozen = ("checkpoints.csv", "items.csv", "private/scoring_keys.json")
        write_json_atomic(stage / "run_manifest.json", {
            "batch_id": destination.name, "study": parent["study"], "round": ROUND, "source_batch_id": source.name,
            "source_manifest_sha256": sha256_file(source / "run_manifest.json"),
            "answer_parser_version": parent["answer_parser_version"], "primary_contrast": parent["primary_contrast"],
            "original_problems": parent["original_problems"], "config": config, "config_sha256": config_hash(config),
            "planned_calls": repeats * sum(map(len, report_items.values())),
            "reused_response_counts": dict(Counter(row["panel_slot"] for row in reused.values())),
            "reused_sources": provenance, "reused_generation_budgets": reused_budgets,
            "file_hashes": {name: sha256_file(stage / name) for name in frozen},
        })
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-run", type=Path, help="Frozen rollout directory (default: rollout 003)")
    parser.add_argument("--run-batch", default="aime24_checkpoint_rollout_004")
    parser.add_argument("--comparison-slot", help="Second model from the source panel (default: phi)")
    parser.add_argument("--reuse-from", type=Path, action="append", default=[], help="Archived frozen rollout, repeatable")
    parser.add_argument("--hf-cache", type=Path, help="Existing Hugging Face cache for collection")
    parser.add_argument("stage", choices=("prepare", "collect", "summarize", "run"))
    args = parser.parse_args()
    try:
        path = batch_directory(args.outputs_root, args.run_batch)
        if args.stage == "prepare" or (args.stage == "run" and not path.exists()):
            source = (args.source_run or batch_directory(args.outputs_root, "aime24_checkpoint_rollout_003")).resolve()
            earlier = source.with_name("aime24_checkpoint_rollout_002")
            archives = [source] if (source / "responses.csv").is_file() else []
            archives.extend(p.resolve() for p in args.reuse_from)
            if (earlier / "responses.csv").is_file():
                archives.append(earlier)
            prepare(source, path, args.comparison_slot or DEFAULT_COMPARISON, archives)
        manifest, _ = load_rollout(path)
        if manifest.get("round") != ROUND:
            raise PipelineError(f"Not a corrected R1 rerun batch: {path}")
        config = manifest["config"]
        if args.comparison_slot is not None and args.comparison_slot != config["comparison_slot"]:
            raise PipelineError("Use a new batch ID to change the frozen comparison model")
        if args.stage in ("collect", "run"):
            if any(model["id"] == RETIRED_MODEL for model in config["models"]):
                raise PipelineError(f"Use a new batch ID without {RETIRED_MODEL}")
            if args.hf_cache is not None:
                os.environ["HF_HUB_CACHE"] = str(args.hf_cache.resolve())
            if config["runtime"].get("local_files_only"):
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                collect_rollout(path)
            finally:
                report = summarize(path)
            if report["required_completed"] != report["required_calls"]:
                raise PipelineError("Some required responses are incomplete. Resume with the same batch ID")
        elif args.stage == "summarize":
            summarize(path)
        if args.stage != "prepare":
            print(path / "rollout_summary.json")
    except (PipelineError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
