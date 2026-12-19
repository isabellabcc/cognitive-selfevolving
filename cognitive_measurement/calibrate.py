"""Fit the primary Rasch measurement model from batch items and scored responses."""

import argparse
import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.common import PipelineError, sha256_file, write_json_atomic
from .batch import batch_directory, new_directory, write_csv
from .irt import fit_rasch


@dataclass(frozen=True)
class Item:
    trajectory_id: str
    item_id: str
    task: str
    index: int
    use: str


def csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise PipelineError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            if None in row or None in row.values():
                raise PipelineError(f"{path}:{reader.line_num}: malformed CSV row")
            yield row


def read_items(path, batch_id):
    items = {}
    primary_stages = set()
    for row in csv_rows(path, ("trajectory_id", "item_id", "analysis_use")):
        key = row["trajectory_id"].strip(), row["item_id"].strip()
        if not all(key) or key in items or row.get("batch_id", batch_id) != batch_id:
            raise PipelineError(f"Invalid, duplicate or cross-batch item: {key}")
        task, index = row.get("task_type", ""), row.get("block_index", "")
        if not task and not index:
            match = re.fullmatch(r"([LR])([0-9]+)", key[1])
            if match:
                task, index = match.groups()
        if task not in {"L", "R"} or not re.fullmatch(r"[0-9]+", index) or (task == "L" and int(index) == 0):
            raise PipelineError(f"{key}: provide task_type L/R and a valid block_index")
        use = row["analysis_use"]
        if use not in {"primary", "copy_control_only", "control_only", "unscorable"}:
            raise PipelineError(f"{key}: unknown analysis_use {use!r}")
        coordinate = key[0], task, int(index)
        if use == "primary":
            if coordinate in primary_stages:
                raise PipelineError(f"Multiple primary items for stage {coordinate}")
            primary_stages.add(coordinate)
        expected_state = int(index) - int(task == "L")
        if row.get("state") and row["state"] != f"H{expected_state}":
            raise PipelineError(f"{key}: expected prefix H{expected_state}")
        items[key] = Item(*key, task, int(index), use)
    if not items:
        raise PipelineError("Empty item bank")
    return items


def response_counts(path, batch_id, items):
    by_id = defaultdict(list)
    for key in items:
        by_id[key[1]].append(key)
    seen = set()
    valid, successes = Counter(), Counter()
    models = set()
    revisions = {}
    missing = 0
    for row in csv_rows(path, ("batch_id", "model_id", "item_id", "repeat_id", "is_correct")):
        model, repeat = row["model_id"].strip(), row["repeat_id"].strip()
        if row["batch_id"] != batch_id or not model or not repeat:
            raise PipelineError("Invalid model_id, repeat_id or batch_id in responses")
        revision = row.get("model_revision", "").strip()
        if revision and revisions.setdefault(model, revision) != revision:
            raise PipelineError(f"Multiple revisions for respondent {model}; use distinct checkpoint IDs")
        item_id = row["item_id"].strip()
        if row.get("trajectory_id"):
            key = row["trajectory_id"].strip(), item_id
        else:
            matches = by_id[item_id]
            if len(matches) != 1:
                raise PipelineError(f"Unknown or ambiguous item_id {item_id!r}; include trajectory_id")
            key = matches[0]
        if key not in items or (model, key, repeat) in seen:
            raise PipelineError(f"Unknown item or duplicate response: {model}, {key}, {repeat}")
        seen.add((model, key, repeat))
        models.add(model)
        value = row["is_correct"].strip().lower()
        if value in {"", "null", "na"}:
            score = None
        elif value in {"0", "1", "false", "true"}:
            score = int(value in {"1", "true"})
        else:
            raise PipelineError(f"Invalid binary score {value!r} for {key}")
        status = row.get("verification_status", "")
        if status and status != {None: "unverifiable", 1: "correct", 0: "incorrect"}[score]:
            raise PipelineError(f"Inconsistent verification_status and is_correct for {key}")
        if score is None:
            missing += 1
        else:
            valid[model, key] += 1
            successes[model, key] += score
    model_ids, keys = sorted(models), sorted(items)
    n = np.array([[valid[m, k] for k in keys] for m in model_ids], dtype=int)
    y = np.array([[successes[m, k] for k in keys] for m in model_ids], dtype=int)
    if not model_ids:
        raise PipelineError("Empty response table")
    return model_ids, [items[k] for k in keys], y, n, revisions, missing


def estimate_columns(name, estimate=None, se=None):
    return {name: estimate, f"{name}_se": se,
            f"{name}_lo95": None if se is None else estimate - 1.96 * se,
            f"{name}_hi95": None if se is None else estimate + 1.96 * se}


BLOCK_FIELDS = ("trajectory_id", "block_index", "local_b", "remaining_b_before", "remaining_b_after",
                "delta_b", "delta_b_se", "delta_b_lo95", "delta_b_hi95",
                "paired_models", "paired_accuracy_gain", "status")


def block_contrasts(items, positions, fit, y, n):
    stages = defaultdict(list)
    blocks = set()
    for col, item in enumerate(items):
        stages[item.trajectory_id, item.task, item.index].append(col)
        if item.index > 0:
            blocks.add((item.trajectory_id, item.index))

    def stage(tid, task, index):
        cols = stages[tid, task, index]
        primary = [col for col in cols if items[col].use == "primary"]
        if not primary:
            reason = "copy_control_only" if any(items[c].use == "copy_control_only" for c in cols) else "no_primary_item"
            return None, reason
        col = primary[0]
        return (col, "ok") if col in positions else (None, "no_scored_responses")

    def difficulty(col):
        return None if col is None else fit.difficulty[positions[col]]

    output = []
    for tid, index in sorted(blocks):
        local, _ = stage(tid, "L", index)
        before, left_status = stage(tid, "R", index - 1)
        after, right_status = stage(tid, "R", index)
        row = {"trajectory_id": tid, "block_index": index, "local_b": difficulty(local),
               "remaining_b_before": difficulty(before), "remaining_b_after": difficulty(after),
               **estimate_columns("delta_b"), "paired_models": 0, "paired_accuracy_gain": None}
        if before is None or after is None:
            row["status"] = f"R{index-1}:{left_status},R{index}:{right_status}"
        else:
            delta, se = fit.difficulty_drop(positions[before], positions[after])
            row.update(estimate_columns("delta_b", delta, se))
            paired = (n[:, before] > 0) & (n[:, after] > 0)
            row["paired_models"] = int(paired.sum())
            if paired.any():
                row["paired_accuracy_gain"] = float(np.mean(
                    y[paired, after] / n[paired, after] - y[paired, before] / n[paired, before]))
            if row["delta_b_lo95"] > 0:
                row["status"] = "easier_after"
            elif row["delta_b_hi95"] < 0:
                row["status"] = "harder_after"
            else:
                row["status"] = "uncertain"
        output.append(row)
    return output


def calibrate(batch_id, outputs_root, items_path=None, responses_path=None, data_kind="observed"):
    batch = batch_directory(outputs_root, batch_id)
    items_path = items_path or batch / "items.csv"
    responses_path = responses_path or batch / "responses.csv"
    destination = batch / "calibration"
    with new_directory(destination) as stage:
        hashes = {str(path.resolve()): sha256_file(path) for path in (items_path, responses_path)}
        item_bank = read_items(items_path, batch_id)
        models, items, y, n, revisions, missing = response_counts(responses_path, batch_id, item_bank)
        active_cols = [j for j, item in enumerate(items) if item.use == "primary" and n[:, j].any()]
        active_rows = np.flatnonzero(n[:, active_cols].any(axis=1))
        ix = np.ix_(active_rows, active_cols)
        fit = fit_rasch(y[ix], n[ix])
        item_pos = {col: i for i, col in enumerate(active_cols)}
        model_pos = {row: i for i, row in enumerate(active_rows)}
        abilities = []
        for row, model in enumerate(models):
            i = model_pos.get(row)
            params = estimate_columns("theta") if i is None else estimate_columns("theta", fit.theta[i], fit.theta_se[i])
            abilities.append({"model_id": model, "model_revision": revisions.get(model),
                              "n_scored_primary": int(n[row, active_cols].sum()), **params})
        parameters = []
        for col, item in enumerate(items):
            i = item_pos.get(col)
            count, correct = int(n[:, col].sum()), int(y[:, col].sum())
            params = estimate_columns("b") if i is None else estimate_columns("b", fit.difficulty[i], fit.difficulty_se[i])
            parameters.append({"trajectory_id": item.trajectory_id, "item_id": item.item_id,
                               "task_type": item.task, "block_index": item.index, "analysis_use": item.use,
                               "n_models_scored": int((n[:, col] > 0).sum()), "n_scored": count, "n_correct": correct,
                               "extreme_item": bool(count and correct in (0, count)), **params})
        blocks = block_contrasts(items, item_pos, fit, y, n)
        write_csv(stage / "abilities.csv", abilities)
        write_csv(stage / "item_parameters.csv", parameters)
        write_csv(stage / "block_diagnostics.csv", blocks, BLOCK_FIELDS)
        for path in (items_path, responses_path):
            if hashes[str(path.resolve())] != sha256_file(path):
                raise PipelineError(f"Input changed during calibration: {path}")
        write_json_atomic(stage / "fit_summary.json", {
            "batch_id": batch_id, "data_kind": data_kind, "estimator": "rasch_joint_map_v1",
            "scale": "sum(theta)=0; discrimination fixed at 1", "ability_prior_sd": 2.0, "difficulty_prior_sd": 2.0,
            "interval_method": "95% joint Laplace posterior approximation; conditional independence of scored responses",
            "models_fitted": len(active_rows), "items_fitted": len(active_cols),
            "scored_primary_responses": int(n[ix].sum()), "scored_excluded_responses": int(n.sum() - n[ix].sum()),
            "unscored_response_rows": missing, "iterations": fit.iterations, "max_gradient": fit.max_gradient,
            "input_sha256": hashes, "files_sha256": {p.name: sha256_file(p) for p in stage.iterdir()},
        })
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    parser.add_argument("--items", type=Path, help="Default: batch directory / items.csv")
    parser.add_argument("--responses", type=Path, help="Default: batch directory / responses.csv")
    parser.add_argument("--data-kind", choices=("observed", "synthetic"), default="observed")
    args = parser.parse_args()
    try:
        print(calibrate(args.batch_id, args.outputs_root, args.items, args.responses, args.data_kind))
    except (PipelineError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
