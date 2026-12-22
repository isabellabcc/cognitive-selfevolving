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
from .aime_base_pilot import ANSWER_PARSER_VERSION, SOLUTION_CUE, AimeBackend, batch_lock, read_csv, score_answer
from .batch import batch_directory, new_directory, write_csv


DEEPSEEK_PREFILL = "deepseek_reasoning_prefill"
PROMPT_STYLES = {"completion", "completion_solution", "chat", DEEPSEEK_PREFILL}
PROMPT_END = "\nContinue the reasoning and provide\nthe final answer."
REASONING_HEADER = "\nPartial reasoning:\n"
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
    if (not models or len({m["slot"] for m in models}) != len(models)
            or len({m["id"] for m in models}) != len(models) or any(
                not m["slot"].strip() or not m["id"].strip()
                or not re.fullmatch(r"[0-9a-f]{40}", m["revision"]) or m["prompt_style"] not in PROMPT_STYLES
                for m in models)):
        raise PipelineError("Expected distinct panel slots and checkpoints with pinned revisions")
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


def split_reasoning_prompt(prompt):
    question, header, prefix = prompt.removesuffix(PROMPT_END).partition(REASONING_HEADER)
    if not header or not prompt.endswith(PROMPT_END):
        raise PipelineError("Expected a frozen question and partial-reasoning prompt")
    return question + header + PROMPT_END, prefix


def render_prompt(prompt, style, tokenizer):
    if style == "completion_solution":
        return prompt + SOLUTION_CUE
    if style not in ("chat", DEEPSEEK_PREFILL):
        return prompt
    user_text, prefix = split_reasoning_prompt(prompt) if style == DEEPSEEK_PREFILL else (prompt, "")
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True,
    )
    if not prefix:
        return rendered
    # Extend the template's open assistant turn without adding EOS or trimming the breakpoint.
    assistant = "<｜Assistant｜>"
    think = "<think>\n"
    if rendered.endswith(assistant):
        rendered += think
    if not rendered.endswith(assistant + think) or "</think>" in prefix or "<think>" in prefix:
        raise PipelineError("Expected an open DeepSeek reasoning turn and an unmarked prefix")
    return rendered + prefix


def response_seed(config, model_id, item, repeat):
    return stable_seed(config["seed"], model_id, item["pair_id"] or item["item_id"], repeat)


def rollout_generation_budget(model, items, tokenizer, requested, requested_by_item=None):
    window = model["context_window"]
    prompt_lengths = {}
    for item in items:
        prompt = render_prompt(item["prompt"], model["prompt_style"], tokenizer)
        prompt_lengths[item["item_id"]] = len(tokenizer.encode(prompt, add_special_tokens=False))
    longest = max(prompt_lengths, key=prompt_lengths.get)
    cap = min(requested, window - prompt_lengths[longest])
    if cap <= 0:
        raise PipelineError(f"{model['id']} cannot fit frozen item {longest} within {window} tokens")
    budget = {
        "model_revision": model["revision"],
        "context_window": window,
        "longest_prompt_item_id": longest,
        "longest_prompt_tokens": prompt_lengths[longest],
        "requested_new_tokens": requested,
        "effective_max_new_tokens": cap,
    }
    if requested_by_item:
        budget["item_overrides"] = {}
        for item_id, limit in requested_by_item.items():
            item_cap = min(limit, window - prompt_lengths[item_id])
            if item_cap <= cap:
                raise PipelineError(f"The length control for {item_id} must exceed the standard cap")
            budget["item_overrides"][item_id] = {
                "requested_new_tokens": limit, "effective_max_new_tokens": item_cap,
            }
    return budget


def collect(path, backend_factory=AimeBackend, repeat=1, slots=(), pair_ids=(), rollout_repeats=()):
    manifest, frozen_items = load_run(path)
    items = frozen_items
    config = manifest["config"]
    keys = load_json(path / "private" / "scoring_keys.json")
    if set(slots) - {model["slot"] for model in config["models"]}:
        raise PipelineError("Unknown model slot for this frozen batch")
    models = [m for m in config["models"] if not slots or m["slot"] in slots]
    if repeat == 2 and not rollout_repeats:
        retest = manifest.get("retest_pair_ids", config.get("retest_pair_ids", []))
        items = [item for item in items if item["pair_id"] in retest]
        if not items:
            raise PipelineError("No retest pairs were frozen in this batch")
    if set(pair_ids) - {item["pair_id"] for item in items}:
        raise PipelineError("Unknown or unavailable pair ID for this round")
    items = [item for item in items if not pair_ids or item["pair_id"] in pair_ids]
    repeat_ids = rollout_repeats or (repeat,)
    repeat_limits = config.get("repeats_by_item", {}) if rollout_repeats else {}
    requested_by_item = config.get("max_new_tokens_by_item", {}) if rollout_repeats else {}
    items_by_slot = config.get("collect_item_ids_by_slot", {}) if rollout_repeats else {}
    reused_caps = config.get("reused_effective_max_new_tokens_by_slot", {}) if rollout_repeats else {}
    output = path / "responses.csv"
    budget_output = path / "generation_budgets.json"
    with batch_lock(path):
        observed = read_csv(output) if output.exists() else []
        budgets = load_json(budget_output) if budget_output.exists() else {}
        records = {(r["model_id"], r["item_id"], int(r["repeat_id"])): r for r in observed}
        if len(records) != len(observed):
            raise PipelineError("Duplicate response keys")
        for model in models:
            selected_ids = items_by_slot.get(model["slot"])
            selected = (item for item in items if selected_ids is None or item["item_id"] in selected_ids)
            ordered = sorted(selected, key=lambda r: stable_seed(config["seed"], model["id"], r["item_id"], "order"))
            missing = [(item, attempt) for attempt in repeat_ids for item in ordered
                       if attempt <= repeat_limits.get(item["item_id"], repeat_ids[-1])
                       and records.get((model["id"], item["item_id"], attempt), {})
                       .get("generation_status") != "completed"]
            if requested_by_item:
                missing.sort(key=lambda task: task[0]["item_id"] in requested_by_item)
            if not missing:
                continue
            backend = backend_factory({"model": {**config["runtime"], **model}, "sampling": config["sampling"]})
            if backend.model_revision != model["revision"]:
                raise PipelineError(f"Loaded revision differs from the frozen revision for {model['id']}")
            max_new_tokens = config["sampling"]["max_new_tokens"]
            overrides = {}
            if rollout_repeats and "context_window" in model:
                budget = rollout_generation_budget(model, frozen_items, backend.tokenizer, max_new_tokens,
                                                   requested_by_item)
                if requested_by_item and budget["effective_max_new_tokens"] != max_new_tokens:
                    raise PipelineError("The standard budget changed for the paired length control")
                reused_cap = reused_caps.get(model["slot"])
                if reused_cap is not None and budget["effective_max_new_tokens"] != reused_cap:
                    raise PipelineError(f"The generation budget differs from reused responses for {model['id']}")
                existing = budgets.get(model["id"])
                if existing is not None and existing != budget:
                    raise PipelineError(f"Generation budget changed for {model['id']}; use a new batch")
                if existing is None:
                    budgets[model["id"]] = budget
                    write_json_atomic(budget_output, budgets)
                max_new_tokens = budget["effective_max_new_tokens"]
                overrides = budget.get("item_overrides", {})
                print(f"{model['slot']} effective max_new_tokens={max_new_tokens}", flush=True)
            for item, attempt in missing:
                prompt = render_prompt(item["prompt"], model["prompt_style"], backend.tokenizer)
                item_limit = overrides.get(item["item_id"], {}).get("effective_max_new_tokens", max_new_tokens)
                seed = response_seed(config, model["id"], item, attempt)
                record = {
                    **{f: item[f] for f in ("batch_id", "item_id", "problem_id", "pair_id", "condition")},
                    "model_id": model["id"], "model_revision": model["revision"], "panel_slot": model["slot"],
                    "repeat_id": attempt, "seed": seed,
                }
                try:
                    result = backend.generate(prompt, seed, item_limit)
                except RuntimeError as exc:
                    record.update(generation_status="generation_error", error=str(exc))
                else:
                    prefilled_thinking = (model["prompt_style"] == DEEPSEEK_PREFILL
                                          and int(item["prefix_char_count"]) > 0)
                    prediction, parse_status = score_response(
                        result["raw_completion"], result["finish_reason"],
                        prefilled_thinking or prompt.rstrip().endswith("<think>"),
                    )
                    record.update(result, generation_status="completed", prediction=prediction,
                                  parse_status=parse_status, is_correct=int(prediction == keys[item["item_id"]]))
                records[model["id"], item["item_id"], attempt] = record
                write_csv(output, records.values(), RESPONSE_FIELDS)
                suffix = f" repeat={attempt}" if rollout_repeats else ""
                print(f"{model['slot']} {item['item_id']} {record['generation_status']}{suffix}", flush=True)
            del backend
            gc.collect()


def summarize(path, report_dir=None):
    report_dir = path if report_dir is None else report_dir
    manifest, items = load_run(path)
    model_ids = [m["id"] for m in manifest["config"]["models"]]
    item_ids = {r["item_id"] for r in items}
    retest_ids = set(manifest.get("retest_pair_ids", manifest["config"].get("retest_pair_ids", [])))
    retest_items = {r["item_id"] for r in items if r["pair_id"] in retest_ids}
    with batch_lock(path):
        observed = read_csv(report_dir / "responses.csv")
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
        write_csv(report_dir / "paired_effects.csv", results, PAIR_SUMMARY_FIELDS)
        if retest_results:
            write_csv(report_dir / "retest_effects.csv", retest_results)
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
                "scored_answers": sum(r["parse_status"] == "ok" for r in model_rows),
                "empty_responses": sum(r["generation_status"] == "completed" and not r["raw_completion"].strip()
                                       for r in model_rows),
                "length_cutoffs": sum(r["finish_reason"] == "length" for r in model_rows),
                "formats_or_unfinished": sum(
                    r["generation_status"] == "completed" and r["parse_status"] not in {"ok", "length_cutoff"}
                    for r in model_rows
                ),
            }
        write_json_atomic(report_dir / "response_qc.json", {
            "batch_id": path.name, "status": "complete" if expected <= scores.keys() else "pending_generation",
            "planned": len(expected), "completed": len(scores.keys() & expected),
            "generation_errors": sum(r["generation_status"] != "completed" for r in first_rows),
            "not_attempted": len(expected) - len(first_rows),
            "retest_planned": len(expected_retest), "retest_completed": len(scores.keys() & expected_retest),
            "length_cutoffs": sum(r["finish_reason"] == "length" for r in first_rows),
            "empty_responses": sum(r["generation_status"] == "completed" and not r["raw_completion"].strip()
                                   for r in first_rows),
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


def rescore(path, source_responses):
    """Apply one frozen answer parser to saved generations without changing their source."""
    manifest, items = load_run(path)
    keys = load_json(path / "private" / "scoring_keys.json")
    expected_items = {r["item_id"]: r for r in items}
    revisions = {m["id"]: m["revision"] for m in manifest["config"]["models"]}
    source_hash = sha256_file(source_responses)
    rows = read_csv(source_responses)
    original_fields = ("prediction", "parse_status", "is_correct")
    changed = 0
    for row in rows:
        item = expected_items.get(row["item_id"])
        fields = ("batch_id", "problem_id", "pair_id", "condition")
        if (item is None or any(row[field] != item[field] for field in fields)
                or row["model_revision"] != revisions.get(row["model_id"])):
            raise PipelineError(f"Stored response does not match the frozen design: {row['item_id']}")
        row.update({"original_" + field: row[field] for field in original_fields})
        if row["generation_status"] != "completed":
            continue
        prediction, status = score_response(
            row["raw_completion"], row["finish_reason"], row["parse_status"] == "unfinished_reasoning",
        )
        correct = str(int(prediction == keys[row["item_id"]]))
        changed += correct != row["is_correct"]
        row.update(prediction=prediction, parse_status=status, is_correct=correct)

    destination = path / ("rescored_" + ANSWER_PARSER_VERSION)
    with new_directory(destination) as stage:
        write_csv(stage / "responses.csv", rows, RESPONSE_FIELDS + tuple("original_" + f for f in original_fields))
        summarize(path, report_dir=stage)
        write_json_atomic(stage / "rescore_manifest.json", {
            "batch_id": path.name, "answer_parser_version": ANSWER_PARSER_VERSION,
            "source_responses": str(source_responses.resolve()), "source_responses_sha256": source_hash,
            "frozen_run_sha256": sha256_file(path / "run_manifest.json"),
            "responses": len(rows), "binary_scores_changed": changed,
        })
    print(destination)


def reuse_first_round(path, previous, source_responses):
    """Reuse completed responses for identical prompts, model settings and seeds."""
    manifest, new_items = load_run(path)
    old_manifest, old_items = load_run(previous)
    config, old_config = manifest["config"], old_manifest["config"]
    if path == previous or any(config[k] != old_config[k] for k in ("seed", "sampling", "runtime")):
        raise PipelineError("Reuse requires a different batch with identical sampling, seed and runtime settings")
    keys = load_json(path / "private" / "scoring_keys.json")
    old_keys = load_json(previous / "private" / "scoring_keys.json")
    old_models = {m["id"]: m for m in old_config["models"]}
    shared_models = {m["id"]: m for m in config["models"] if m == old_models.get(m["id"])}
    old_items = {r["item_id"]: r for r in old_items}
    body_fields = ("prompt", "problem_id", "trajectory_id", "pair_id", "condition")
    shared_items = {
        r["item_id"]: r for r in new_items
        if r["item_id"] in old_items and keys[r["item_id"]] == old_keys.get(r["item_id"])
        and all(r[k] == old_items[r["item_id"]][k] for k in body_fields)
    }
    source_hash = sha256_file(source_responses)
    reused = {}
    for row in read_csv(source_responses):
        if row["repeat_id"] != "1" or row["generation_status"] != "completed":
            continue
        item_id, model_id = row["item_id"], row["model_id"]
        if item_id not in shared_items or model_id not in shared_models:
            continue
        model, item = shared_models[model_id], shared_items[item_id]
        if (row["batch_id"] != previous.name or row["model_revision"] != model["revision"]
                or row["panel_slot"] != model["slot"] or int(row["seed"]) != response_seed(config, model_id, item, 1)
                or any(row[k] != item[k] for k in ("problem_id", "pair_id", "condition"))
                or (model_id, item_id) in reused):
            raise PipelineError(f"Source response does not match the reusable frozen task: {model_id} {item_id}")
        prediction, status = score_response(
            row["raw_completion"], row["finish_reason"], row["parse_status"] == "unfinished_reasoning",
        )
        reused[model_id, item_id] = {
            **{field: row[field] for field in RESPONSE_FIELDS},
            "batch_id": path.name, "prediction": prediction, "parse_status": status,
            "is_correct": int(prediction == keys[item_id]),
        }
    if not reused:
        raise PipelineError("No completed first-round responses match the new frozen batch")
    output = path / "responses.csv"
    with batch_lock(path):
        if output.exists():
            raise PipelineError(f"Reuse must occur before new collection begins: {output}")
        write_json_atomic(path / "reuse_manifest.json", {
            "batch_id": path.name, "previous_batch": previous.name,
            "previous_run_sha256": sha256_file(previous / "run_manifest.json"),
            "source_responses_sha256": source_hash,
            "answer_parser_version": ANSWER_PARSER_VERSION,
            "reused_counts_by_model": {
                model_id: sum(key[0] == model_id for key in reused) for model_id in shared_models
            },
        })
        write_csv(output, reused.values(), RESPONSE_FIELDS)
    print(f"Reused {len(reused)} first-round responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--source-batch", default="aime24_editpilot_001")
    parser.add_argument("--run-batch", default="aime24_editpilot_run_001")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--config", type=Path, default=Path("configs/aime2024_edit_pilot.yaml"))
    initial = sub.add_parser("collect")
    initial.add_argument("--slot", action="append", default=[], help="run only this frozen panel slot (repeatable)")
    initial.add_argument("--pair", action="append", default=[], help="run only this frozen pair (repeatable)")
    sub.add_parser("retest")
    sub.add_parser("summarize")
    regrade = sub.add_parser("rescore", help="regrade stored outputs into a separate report directory")
    regrade.add_argument("--responses", required=True, type=Path)
    reuse = sub.add_parser("reuse", help="reuse completed responses with identical frozen settings")
    reuse.add_argument("--from-run", required=True)
    reuse.add_argument("--responses", required=True, type=Path)
    args = parser.parse_args()
    try:
        source = batch_directory(args.outputs_root, args.source_batch)
        destination = batch_directory(args.outputs_root, args.run_batch)
        if args.command == "prepare":
            prepare_run(source, destination, args.config)
        elif args.command == "collect":
            collect(destination, slots=args.slot, pair_ids=args.pair)
        elif args.command == "retest":
            collect(destination, repeat=2)
        elif args.command == "rescore":
            rescore(destination, args.responses)
        elif args.command == "reuse":
            previous = batch_directory(args.outputs_root, args.from_run)
            reuse_first_round(destination, previous, args.responses)
        else:
            summarize(destination)
    except (PipelineError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
