"""Freeze, collect and summarize AIME edit-pair pilot responses."""

from __future__ import annotations

import argparse
import gc
import json
import re
from collections import defaultdict
from pathlib import Path

import yaml

from pipeline.common import PipelineError, config_hash, sha256_file, stable_seed, write_json_atomic
from .aime_base_pilot import AimeBackend, batch_lock, read_csv, score_answer
from .batch import batch_directory, new_directory, write_csv


SLOTS = {"weak", "lower_middle", "upper_middle", "strong"}
PROMPT_END = "\nContinue the reasoning and provide\nthe final answer."
RESPONSE_FIELDS = (
    "batch_id", "item_id", "problem_id", "pair_id", "condition", "model_id", "model_revision",
    "panel_slot", "repeat_id", "seed", "generation_status", "raw_completion", "finish_reason",
    "prompt_token_count", "completion_token_count", "prediction", "parse_status", "is_correct", "error",
)
PAIR_SUMMARY_FIELDS = (
    "pair_id", "problem_id", "edit_type", "planned_model_pairs", "completed_model_pairs",
    "both_correct", "retain_only_correct", "delete_only_correct", "neither_correct", "delta_retain_minus_delete",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hashes(path, hashes):
    for name, digest in hashes.items():
        if sha256_file(path / name) != digest:
            raise PipelineError(f"File differs from the frozen input: {path / name}")


def read_config(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    models = config["models"]
    if (len(models) != 4 or {m["slot"] for m in models} != SLOTS
            or len({m["id"] for m in models}) != 4 or any(
                not re.fullmatch(r"[0-9a-f]{40}", m["revision"]) or m["prompt_style"] not in {"completion", "chat"}
                for m in models)):
        raise PipelineError("Expected four distinct panel checkpoints with pinned revisions")
    return config


def intact_delimiters(text):
    """Reject prefixes that cut through a display, inline formula or code fence."""
    closings = {r"\(": r"\)", r"\[": r"\]"}
    stack = []
    for token in re.findall(r"\\[()[\]]", text):
        if token in closings:
            stack.append(closings[token])
        elif not stack or stack.pop() != token:
            return False
    dollars = re.findall(r"(?<!\\)\$\$?", text)
    return (not stack and all(dollars.count(token) % 2 == 0 for token in ("$", "$$"))
            and len(re.findall(r"(?m)^\s*\x60\x60\x60", text)) % 2 == 0)


def verified_block_boundaries(rows, trajectories):
    groups = defaultdict(list)
    for row in rows:
        groups[row["trajectory_id"]].append(row)
    result = {}
    for tid, trajectory in trajectories.items():
        raw = trajectory["raw_completion"]
        end = 0
        boundaries = {0}
        for block in sorted(groups[tid], key=lambda row: int(row["span_start"])):
            start, stop = int(block["span_start"]), int(block["span_end"])
            if not end == start < stop <= len(raw) or raw[start:stop] != block["raw_block"]:
                break
            end = stop
            boundaries.add(end)
        else:
            if end == len(raw):
                result[tid] = boundaries
    return result


def pair_rejection(pair, items, keys, trajectories, boundaries):
    trajectory = trajectories.get(pair["trajectory_id"])
    keep, delete = pair["retain_item_id"], pair["delete_item_id"]
    membership = (
        ("pair_id", pair["pair_id"]), ("problem_id", pair["problem_id"]), ("trajectory_id", pair["trajectory_id"]),
        ("collection_role", "paired_pilot"),
    )
    if (keep == delete or not trajectory or trajectory["problem_id"] != pair["problem_id"]
            or any(item_id not in items or item_id not in keys
                   or any(items[item_id].get(k) != v for k, v in membership + (("condition", condition),))
                   for item_id, condition in ((keep, "retain"), (delete, "delete")))):
        return "broken_pair_membership"
    gold = keys[keep]
    completion = trajectory["raw_completion"]
    if (gold != keys[delete] or not isinstance(gold, int) or not 0 <= gold <= 999
            or trajectory.get("sft_fits") != "1" or score_answer(completion, "eos")[1] != gold):
        return "candidate_answer_or_sft_failed"
    try:
        start, end, checkpoint = [int(pair[field]) for field in ("span_start", "span_end", "checkpoint_end")]
        cutoff = min(int(trajectory[field]) for field in ("near_answer_start", "explicit_answer_start"))
    except (KeyError, ValueError):
        return "missing_or_invalid_offsets"
    if (not 0 <= start < end <= checkpoint <= cutoff <= len(completion)
            or not {start, end, checkpoint} <= boundaries.get(pair["trajectory_id"], set())
            or completion[start:end] != pair["deleted_text"] or not completion[start:end].strip()):
        return "span_or_checkpoint_mismatch"
    before = completion[:checkpoint]
    after = completion[:start] + completion[end:checkpoint]
    header = f"Question:\n{trajectory['question']}\nPartial reasoning:\n"
    if (not after.strip() or items[keep]["prompt"] != header + before + PROMPT_END
            or items[delete]["prompt"] != header + after + PROMPT_END):
        return "prompts_do_not_match_original_edit"
    if any(not intact_delimiters(prefix) for prefix in (before, after)):
        return "incomplete_formula_or_code"
    if any(re.search(rf"(?<![0-9])0*{gold}(?![0-9])", prefix) for prefix in (before, after)):
        return "answer_literal_in_prefix"
    return ""


def prepare_run(source, run_dir, config_path):
    source_manifest = load_json(source / "manifest.json")
    if source_manifest["batch_id"] != source.name:
        raise PipelineError("Source directory does not match the annotated batch ID")
    check_hashes(source, source_manifest["file_hashes"])
    pairs = read_csv(source / "edit_pairs.csv")
    source_items = read_csv(source / "items.csv")
    source_keys = load_json(source / "private" / "scoring_keys.json")["answers_by_item_id"]
    trajectory_table = source / "trajectories.csv"
    if not trajectory_table.exists():
        trajectory_table = source / "review_queue.csv"  # Historical filename for AIME 2024 originals.
    trajectories = {r["trajectory_id"]: r for r in read_csv(trajectory_table)}
    items_by_id = {r["item_id"]: r for r in source_items}
    pairs_by_id = {r["pair_id"]: r for r in pairs}
    if len(items_by_id) != len(source_items) or len(pairs_by_id) != len(pairs):
        raise PipelineError("Duplicate input item or pair ID")
    boundaries = verified_block_boundaries(read_csv(source / "blocks.csv"), trajectories)
    audit = []
    selected_pairs = []
    for pair in pairs:
        reason = pair_rejection(pair, items_by_id, source_keys, trajectories, boundaries)
        audit.append({
            "pair_id": pair["pair_id"], "problem_id": pair["problem_id"], "trajectory_id": pair["trajectory_id"],
            "status": "excluded" if reason else "accepted", "reason": reason,
        })
        if not reason:
            selected_pairs.append(pair)
    problem_ids = {p["problem_id"] for p in selected_pairs}
    trajectory_ids = {p["trajectory_id"] for p in selected_pairs}
    gate = source_manifest["start_gate"]
    passed = len(trajectory_ids) >= gate["usable_trajectories"] and len(problem_ids) >= gate["distinct_problems"]
    config = read_config(config_path)
    retest = {}
    selected_ids = {p["pair_id"] for p in selected_pairs}
    for plan_id in config.get("retest_pair_ids", []):
        if plan_id not in pairs_by_id:
            raise PipelineError(f"Unknown retest pair in config: {plan_id}")
        pid = pairs_by_id[plan_id]["problem_id"]
        if pid not in retest:
            retest[pid] = plan_id if plan_id in selected_ids else next(
                (p["pair_id"] for p in selected_pairs if p["problem_id"] == pid), None,
            )
    retest_ids = [pair_id for pair_id in retest.values() if pair_id is not None]
    item_ids = {p[field] for p in selected_pairs for field in ("retain_item_id", "delete_item_id")}
    items = [
        {**row, "batch_id": run_dir.name} for row in source_items
        if row["item_id"] in item_ids
        or config["include_r0"] and row["collection_role"] == "optional_pilot_baseline"
        and row["problem_id"] in problem_ids
    ]
    if not item_ids <= {row["item_id"] for row in items} or len(items) != len({r["item_id"] for r in items}):
        raise PipelineError("Selected pairs must each have two distinct prompts")
    with new_directory(run_dir) as stage:
        (stage / "private").mkdir()
        write_csv(stage / "items.csv", items, list(source_items[0]))
        write_csv(stage / "pair_qc.csv", audit, ("pair_id", "problem_id", "trajectory_id", "status", "reason"))
        fields = ("pair_id", "problem_id", "trajectory_id", "edit_type", "retain_item_id", "delete_item_id")
        write_csv(stage / "approved_pairs.csv", [{f: row[f] for f in fields} for row in selected_pairs], fields)
        write_json_atomic(stage / "private" / "scoring_keys.json", {r["item_id"]: source_keys[r["item_id"]] for r in items})
        write_json_atomic(stage / "run_manifest.json", {
            "batch_id": run_dir.name, "source_batch_id": source.name,
            "source_manifest_sha256": sha256_file(source / "manifest.json"),
            "config": config, "config_sha256": config_hash(config),
            "approval_method": "automatic_structural_checks_v1",
            "quality_gate_passed": passed,
            "approved_original_problems": len(problem_ids), "approved_trajectories": len(trajectory_ids),
            "planned_pairs": len(selected_pairs), "planned_calls": len(items) * len(config["models"]),
            "retest_pair_ids": retest_ids,
            "planned_retest_calls": len(retest_ids) * 2 * len(config["models"]),
            "file_hashes": {name: sha256_file(stage / name) for name in (
                "items.csv", "approved_pairs.csv", "private/scoring_keys.json", "pair_qc.csv",
            )},
        })


def load_run(path):
    manifest = load_json(path / "run_manifest.json")
    check_hashes(path, manifest["file_hashes"])
    if manifest["batch_id"] != path.name or config_hash(manifest["config"]) != manifest["config_sha256"]:
        raise PipelineError(f"Run manifest differs from the frozen configuration: {path}")
    if not manifest.get("quality_gate_passed", True):
        raise PipelineError(f"Automatic coverage gate not met. See {path / 'pair_qc.csv'} and prepare a new batch.")
    return manifest, read_csv(path / "items.csv")


def score_response(raw, reason, require_think_end):
    if reason == "length":
        return None, "length_cutoff"
    if "</think>" not in raw and (require_think_end or "<think>" in raw):
        return None, "unfinished_reasoning"
    _, prediction, status = score_answer(raw, reason)
    return prediction, status


def collect(path, backend_factory=AimeBackend, repeat=1):
    manifest, items = load_run(path)
    config = manifest["config"]
    keys = load_json(path / "private" / "scoring_keys.json")
    if repeat == 2:
        retest = manifest.get("retest_pair_ids", config.get("retest_pair_ids", []))
        items = [item for item in items if item["pair_id"] in retest]
        if not items:
            raise PipelineError("No retest pairs were frozen in this batch")
    output = path / "responses.csv"
    with batch_lock(path):
        observed = read_csv(output) if output.exists() else []
        records = {(r["model_id"], r["item_id"], int(r["repeat_id"])): r for r in observed}
        if len(records) != len(observed):
            raise PipelineError("Duplicate response keys")
        for model in config["models"]:
            missing = [r for r in items if records.get((model["id"], r["item_id"], repeat), {})
                       .get("generation_status") != "completed"]
            if not missing:
                continue
            backend = backend_factory({"model": {**config["runtime"], **model}, "sampling": config["sampling"]})
            if backend.model_revision != model["revision"]:
                raise PipelineError(f"Loaded revision differs from the frozen revision for {model['id']}")
            for item in sorted(missing, key=lambda r: stable_seed(config["seed"], model["id"], r["item_id"], "order")):
                prompt = item["prompt"]
                if model["prompt_style"] == "chat":
                    prompt = backend.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                    )
                seed = stable_seed(config["seed"], model["id"], item["pair_id"] or item["item_id"], repeat)
                record = {
                    **{f: item[f] for f in ("batch_id", "item_id", "problem_id", "pair_id", "condition")},
                    "model_id": model["id"], "model_revision": model["revision"], "panel_slot": model["slot"],
                    "repeat_id": repeat, "seed": seed,
                }
                try:
                    result = backend.generate(prompt, seed, config["sampling"]["max_new_tokens"])
                except RuntimeError as exc:
                    record.update(generation_status="generation_error", error=str(exc))
                else:
                    prediction, parse_status = score_response(
                        result["raw_completion"], result["finish_reason"], prompt.rstrip().endswith("<think>"),
                    )
                    record.update(result, generation_status="completed", prediction=prediction,
                                  parse_status=parse_status, is_correct=int(prediction == keys[item["item_id"]]))
                records[model["id"], item["item_id"], repeat] = record
                write_csv(output, records.values(), RESPONSE_FIELDS)
                print(f"{model['slot']} {item['item_id']} {record['generation_status']}", flush=True)
            del backend
            gc.collect()


def summarize(path):
    manifest, items = load_run(path)
    model_ids = [m["id"] for m in manifest["config"]["models"]]
    item_ids = {r["item_id"] for r in items}
    retest_ids = set(manifest.get("retest_pair_ids", manifest["config"].get("retest_pair_ids", [])))
    retest_items = {r["item_id"] for r in items if r["pair_id"] in retest_ids}
    with batch_lock(path):
        observed = read_csv(path / "responses.csv")
        responses = {(r["model_id"], r["item_id"], int(r["repeat_id"])): r for r in observed}
        expected = {(model_id, item_id, 1) for model_id in model_ids for item_id in item_ids}
        expected_retest = {(model_id, item_id, 2) for model_id in model_ids for item_id in retest_items}
        if len(responses) != len(observed) or not responses.keys() <= expected | expected_retest:
            raise PipelineError("Response keys differ from the frozen design")
        scores = {k: int(r["is_correct"]) for k, r in responses.items() if r["generation_status"] == "completed"}
        results = []
        retest_results = []
        for pair in read_csv(path / "approved_pairs.csv"):
            counts = {(1, 1): 0, (1, 0): 0, (0, 1): 0, (0, 0): 0}
            for model in model_ids:
                retain = scores.get((model, pair["retain_item_id"], 1))
                delete = scores.get((model, pair["delete_item_id"], 1))
                if retain is not None and delete is not None:
                    counts[retain, delete] += 1
            n = sum(counts.values())
            results.append({
                **{f: pair[f] for f in ("pair_id", "problem_id", "edit_type")},
                "planned_model_pairs": len(model_ids), "completed_model_pairs": n,
                "both_correct": counts[1, 1], "retain_only_correct": counts[1, 0],
                "delete_only_correct": counts[0, 1], "neither_correct": counts[0, 0],
                "delta_retain_minus_delete": (counts[1, 0] - counts[0, 1]) / n if n else None,
            })
            if pair["pair_id"] in retest_ids:
                contrasts = []
                for model in model_ids:
                    keys = [(model, pair[field], repeat) for repeat in (1, 2)
                            for field in ("retain_item_id", "delete_item_id")]
                    if all(key in scores for key in keys):
                        keep1, delete1, keep2, delete2 = (scores[key] for key in keys)
                        contrasts.append((keep1 - delete1, keep2 - delete2))
                first, second = (
                    tuple(sum(values) / len(values) for values in zip(*contrasts))
                    if contrasts else (None, None)
                )
                retest_results.append({
                    "pair_id": pair["pair_id"], "problem_id": pair["problem_id"],
                    "matched_models": len(contrasts), "delta_first": first, "delta_second": second,
                    "same_nonzero_direction": int(first * second > 0) if first and second else None,
                })
        write_csv(path / "paired_effects.csv", results, PAIR_SUMMARY_FIELDS)
        if retest_results:
            write_csv(path / "retest_effects.csv", retest_results)
        primary_ids = {r["item_id"] for r in items if r["collection_role"] == "paired_pilot"}
        item_responses = [[scores[model, item, 1] for model in model_ids if (model, item, 1) in scores]
                          for item in primary_ids]
        first_rows = [r for r in observed if r["repeat_id"] == "1"]
        by_model = {}
        for model in model_ids:
            model_rows = [r for r in first_rows if r["model_id"] == model]
            by_model[model] = {
                "completed": sum(r["generation_status"] == "completed" for r in model_rows),
                "correct": sum(r["is_correct"] == "1" for r in model_rows),
                "length_cutoffs": sum(r["finish_reason"] == "length" for r in model_rows),
                "formats_or_unfinished": sum(
                    r["generation_status"] == "completed" and r["parse_status"] not in {"ok", "length_cutoff"}
                    for r in model_rows
                ),
            }
        write_json_atomic(path / "response_qc.json", {
            "batch_id": path.name, "status": "complete" if expected <= scores.keys() else "pending_generation",
            "planned": len(expected), "completed": len(scores.keys() & expected),
            "generation_errors": sum(r["generation_status"] != "completed" for r in first_rows),
            "not_attempted": len(expected) - len(first_rows),
            "retest_planned": len(expected_retest), "retest_completed": len(scores.keys() & expected_retest),
            "length_cutoffs": sum(r["finish_reason"] == "length" for r in first_rows),
            "format_or_unfinished_failures": sum(
                r["parse_status"] not in {"ok", "length_cutoff"} and r["generation_status"] == "completed"
                for r in first_rows
            ),
            "first_round_by_model": by_model,
            "all_correct_full_panel_items": sum(len(s) == len(model_ids) and all(s) for s in item_responses),
            "all_incorrect_full_panel_items": sum(len(s) == len(model_ids) and not any(s) for s in item_responses),
            "primary_paired_items": len(primary_ids),
            "scoring_policy": "Completed format failures and length cutoffs count as zero; generation errors remain missing.",
            "scope": "Paired pilot and optional descriptive retest on four problems. No per-item 2PL fit.",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-batch", default="aime24_editpilot_001")
    parser.add_argument("--run-batch", default="aime24_editpilot_run_001")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--config", type=Path, default=Path("configs/aime2024_edit_pilot.yaml"))
    sub.add_parser("collect")
    sub.add_parser("retest")
    sub.add_parser("summarize")
    args = parser.parse_args()
    try:
        source = batch_directory(args.outputs_root, args.source_batch)
        destination = batch_directory(args.outputs_root, args.run_batch)
        if args.command == "prepare":
            prepare_run(source, destination, args.config)
        elif args.command in {"collect", "retest"}:
            collect(destination, repeat=2 if args.command == "retest" else 1)
        else:
            summarize(destination)
    except (PipelineError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
