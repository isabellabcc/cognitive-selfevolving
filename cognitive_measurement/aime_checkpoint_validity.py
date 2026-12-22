"""Check R1 continuation, sensitivity to a wrong intermediate value, and II-7 r0 truncation."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from pipeline.common import PipelineError, config_hash, sha256_file, write_json_atomic

from .aime_checkpoint_rollout import load_rollout, validate_response
from .aime_edit_pilot import (
    DEEPSEEK_PREFILL, PROMPT_END, RESPONSE_FIELDS, batch_lock, collect, load_json, load_run,
    read_csv, response_seed, split_reasoning_prompt,
)
from .batch import batch_directory, new_directory, write_csv


STUDY = "aime_checkpoint_validity"
R1 = "deepseek_distill"
CLEAN = "aime-2024-I-01-late"
PERTURBED = CLEAN + "-t34"
SECOND_CHECK = "aime-2024-II-07-late"
SHORT = "aime-2024-II-07-r0"
LONG = SHORT + "-long"
ORIGINAL_VALUE = "t = 24 minutes."
CHANGED_VALUE = "t = 34 minutes."


def perturb(item, original=ORIGINAL_VALUE, changed=CHANGED_VALUE, *, item_id=PERTURBED, condition="late_t34"):
    user_text, prefix = split_reasoning_prompt(item["prompt"])
    before, match, after = prefix.rpartition(original)
    if not match or after.strip():
        raise PipelineError(f"Expected {item_id} to end its frozen late prefix at {original!r}")
    prefix = before + changed + after
    return {**item, "item_id": item_id, "condition": condition, "prefix_char_count": len(prefix),
            "prompt": user_text.removesuffix(PROMPT_END) + prefix + PROMPT_END}


def reuse_short_baseline(path, source_config, model, item, key):
    manifest, items = load_rollout(path)
    config = manifest["config"]
    old_item = next((row for row in items if row["item_id"] == SHORT), None)
    old_key = load_json(path / "private" / "scoring_keys.json").get(SHORT)
    if (old_item != {**item, "batch_id": path.name} or key != old_key or model not in config["models"]
            or any(config[name] != source_config[name] for name in ("seed", "sampling", "runtime"))):
        raise PipelineError(f"The short R1 baseline differs from the frozen input in {path}")
    output = path / "responses.csv"
    source_hash = sha256_file(output)
    budget = load_json(path / "generation_budgets.json").get(model["id"], {})
    max_tokens = config["sampling"]["max_new_tokens"]
    if (budget.get("model_revision") != model["revision"] or budget.get("requested_new_tokens") != max_tokens
            or budget.get("effective_max_new_tokens") != max_tokens):
        raise PipelineError(f"The short R1 baseline has a different or missing budget in {path}")
    repeats = range(1, min(config["repeats_per_state"], source_config["repeats_per_state"]) + 1)
    records = {}
    for row in read_csv(output):
        if row["model_id"] != model["id"] or row["item_id"] != SHORT or row["generation_status"] != "completed":
            continue
        if int(row["repeat_id"]) not in repeats:
            continue
        repeat = validate_response(row, old_item, model, config, repeats)
        if repeat in records:
            raise PipelineError(f"Duplicate short R1 baseline repeat {repeat} in {path}")
        records[repeat] = {**row, "batch_id": item["batch_id"]}
    if sha256_file(output) != source_hash:
        raise PipelineError(f"The source responses changed during reuse in {path}")
    return list(records.values()), {"batch_id": path.name, "responses_sha256": source_hash,
                                    "repeats": sorted(records)}


def prepare(source, destination, spot_repeats=2, long_tokens=32768, reuse_from=None):
    parent, rows = load_rollout(source)
    source_config = parent["config"]
    repeats = source_config["repeats_per_state"]
    model = next((m for m in source_config["models"] if m["slot"] == R1), None)
    if model is None or model["prompt_style"] != "chat" or "context_window" not in model:
        raise PipelineError("Expected the original R1 chat baseline with a frozen context window")
    short_tokens = source_config["sampling"]["max_new_tokens"]
    if not 1 <= spot_repeats <= repeats or not short_tokens < long_tokens <= model["context_window"]:
        raise PipelineError(f"Use 1–{repeats} spot repeats and a long budget above {short_tokens} within the context window")
    source_items = {row["item_id"]: {**row, "batch_id": destination.name} for row in rows}
    clean, second, short = (source_items[item_id] for item_id in (CLEAN, SECOND_CHECK, SHORT))
    for item, has_prefix in ((clean, True), (second, True), (short, False)):
        _, prefix = split_reasoning_prompt(item["prompt"])
        if len(prefix) != int(item["prefix_char_count"]) or bool(prefix) != has_prefix:
            raise PipelineError(f"Source checkpoint text differs from its frozen offset: {item['item_id']}")
    long = {**short, "item_id": LONG, "condition": "r0_long"}
    items = [clean, second, perturb(clean), short, long]
    limits = {CLEAN: spot_repeats, SECOND_CHECK: spot_repeats, PERTURBED: spot_repeats, SHORT: repeats, LONG: repeats}
    config = {**source_config, "models": [{**model, "prompt_style": DEEPSEEK_PREFILL}],
              "repeats_by_item": limits, "max_new_tokens_by_item": {LONG: long_tokens}}
    source_keys = load_json(source / "private" / "scoring_keys.json")
    keys = {CLEAN: source_keys[CLEAN], SECOND_CHECK: source_keys[SECOND_CHECK], PERTURBED: source_keys[CLEAN],
            SHORT: source_keys[SHORT], LONG: source_keys[SHORT]}
    records, reuse = [], None
    if reuse_from is not None:
        records, reuse = reuse_short_baseline(reuse_from, source_config, model, short, keys[SHORT])
    with new_directory(destination) as stage:
        (stage / "private").mkdir()
        write_csv(stage / "items.csv", items)
        write_json_atomic(stage / "private" / "scoring_keys.json", keys)
        write_json_atomic(stage / "run_manifest.json", {
            "batch_id": destination.name, "study": STUDY, "source_batch_id": source.name,
            "source_manifest_sha256": sha256_file(source / "run_manifest.json"),
            "answer_parser_version": parent["answer_parser_version"], "config": config,
            "config_sha256": config_hash(config), "planned_calls": sum(limits.values()),
            "reused_short_baseline": reuse,
            "file_hashes": {name: sha256_file(stage / name) for name in ("items.csv", "private/scoring_keys.json")},
        })
        if records:
            write_csv(stage / "responses.csv", records, RESPONSE_FIELDS)


def outcome(row):
    if row is None:
        return "pending"
    if row["generation_status"] != "completed":
        return "generation_error"
    if row["finish_reason"] == "length":
        return "length_cutoff"
    if row["parse_status"] != "ok":
        return row["parse_status"]
    return "correct" if row["is_correct"] == "1" else "wrong"


def summarize(path):
    manifest, items = load_run(path)
    if manifest["study"] != STUDY:
        raise PipelineError(f"Not an R1 validity run: {path}")
    config = manifest["config"]
    model, = config["models"]
    limits = config["repeats_by_item"]
    by_id = {row["item_id"]: row for row in items}
    report_path = path / "validity_report.json"
    with batch_lock(path):
        response_path = path / "responses.csv"
        rows = read_csv(response_path) if response_path.exists() else []
        observed = {}
        for row in rows:
            item_id = row["item_id"]
            repeat = validate_response(row, by_id[item_id], model, config, range(1, limits[item_id] + 1))
            if row["model_id"] != model["id"] or (item_id, repeat) in observed:
                raise PipelineError(f"Invalid or duplicate response for {item_id} repeat {repeat}")
            observed[item_id, repeat] = row

        def sample(item_id, repeat):
            row = observed.get((item_id, repeat), {})
            return {"seed": response_seed(config, model["id"], by_id[item_id], repeat), "outcome": outcome(row or None),
                    **{key: row.get(key) for key in ("finish_reason", "prediction", "prompt_token_count",
                                                      "completion_token_count")}}

        openings = {}
        for item_id in (CLEAN, SECOND_CHECK, PERTURBED):
            _, prefix = split_reasoning_prompt(by_id[item_id]["prompt"])
            openings[item_id] = {
                "prefill_tail": prefix[-380:],
                "repeats": [{"repeat": repeat, **sample(item_id, repeat),
                             "continuation_start": observed.get((item_id, repeat), {}).get("raw_completion", "")[:1200]}
                            for repeat in range(1, limits[item_id] + 1)],
            }
        length_pairs = []
        short_cap = config["sampling"]["max_new_tokens"]
        for repeat in range(1, limits[LONG] + 1):
            short, long = (observed.get((item_id, repeat), {}).get("raw_completion", "") for item_id in (SHORT, LONG))
            short_sample, long_sample = sample(SHORT, repeat), sample(LONG, repeat)
            long_count = long_sample["completion_token_count"]
            length_pairs.append({"repeat": repeat, "short": short_sample, "long": long_sample,
                                 "long_ran_past_short_cap": int(long_count) > short_cap if long_count else None,
                                 "long_text_starts_with_short_text": long.startswith(short) if short and long else None,
                                 "shared_text_prefix_chars": len(os.path.commonprefix((short, long))) if short and long else None})
        counts = Counter((pair["short"]["outcome"], pair["long"]["outcome"]) for pair in length_pairs)
        budget_path = path / "generation_budgets.json"
        write_json_atomic(report_path, {
            "batch_id": path.name, "source_batch_id": manifest["source_batch_id"],
            "planned": manifest["planned_calls"], "completed": sum(r["generation_status"] == "completed" for r in rows),
            "continuation_and_perturbation": openings, "length_pairs": length_pairs,
            "length_outcome_counts": [{"short": a, "long": b, "count": n} for (a, b), n in counts.items()],
            "generation_budgets": load_json(budget_path) if budget_path.exists() else {},
            "reused_short_baseline": manifest["reused_short_baseline"],
        })
    print(report_path)
    return len(rows) == manifest["planned_calls"] and all(r["generation_status"] == "completed" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-run", type=Path, help="Frozen rollout directory (defaults to rollout 003)")
    parser.add_argument("--run-batch", default="aime24_checkpoint_validity_004")
    reuse_mode = parser.add_mutually_exclusive_group()
    reuse_mode.add_argument("--reuse-from", type=Path, help="Frozen rollout with existing II-07 R1 r0 responses")
    reuse_mode.add_argument("--fresh-short", action="store_true", help="Run the short baseline in the current environment")
    parser.add_argument("--spot-repeats", type=int, help="Repeats per prefill condition (default: 2)")
    parser.add_argument("--long-max-new-tokens", type=int, help="Budget for II-7 r0 only (default: 32768)")
    parser.add_argument("--hf-cache", type=Path, help="Existing cache for the pinned model and tokenizer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    try:
        path = batch_directory(args.outputs_root, args.run_batch)
        if not path.exists() and not args.report_only:
            source = args.source_run or batch_directory(args.outputs_root, "aime24_checkpoint_rollout_003")
            reuse = args.reuse_from
            if not args.fresh_short and reuse is None and (source / "responses.csv").exists():
                reuse = source
            spot = 2 if args.spot_repeats is None else args.spot_repeats
            long = 32768 if args.long_max_new_tokens is None else args.long_max_new_tokens
            prepare(source.resolve(), path, spot, long, reuse)
        manifest, _ = load_run(path)
        if manifest["study"] != STUDY:
            raise PipelineError(f"Not an R1 validity run: {path}")
        if args.fresh_short and manifest["reused_short_baseline"] is not None:
            raise PipelineError("Use a new batch ID to collect the short baseline afresh")
        config = manifest["config"]
        if ((args.spot_repeats is not None and args.spot_repeats != config["repeats_by_item"][CLEAN])
                or (args.long_max_new_tokens is not None and args.long_max_new_tokens != config["max_new_tokens_by_item"][LONG])):
            raise PipelineError("Use a new batch ID to change the frozen repeats or length budget")
        if not (args.prepare_only or args.report_only):
            if args.hf_cache is not None:
                os.environ["HF_HUB_CACHE"] = str(args.hf_cache.resolve())
            if config["runtime"].get("local_files_only"):
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                collect(path, rollout_repeats=tuple(range(1, config["repeats_per_state"] + 1)))
            finally:
                complete = summarize(path)
            if not complete:
                raise PipelineError("Generation is incomplete. Run again with the same batch ID to resume")
        else:
            summarize(path)
    except (PipelineError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
