"""Freeze the feasibility protocol, annotation sample and worked items for one batch."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from pipeline.common import (
    PipelineError, canonical_json, normalize_problem, read_jsonl, sha256_file,
    sha256_text, stable_seed, write_json_atomic,
)
from pipeline.star_pool import pool_content_hash
from .batch import batch_directory, new_directory, write_csv


PACKAGE = Path(__file__).resolve().parent
FIELDS = ("trajectory_id", "problem_id", "question", "reasoning_text", "completion_token_count")


def load_candidates(review_csv: Path | None, star_root: Path | None):
    if review_csv is not None:
        with review_csv.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        provenance = {"kind": "review_export", "pool_hash": None, "source": str(review_csv.resolve()),
                      "source_sha256": sha256_file(review_csv)}
    else:
        pool_dir = star_root / "star" / "pools"
        pool = list(read_jsonl(pool_dir / "ordinary_correct.jsonl"))
        manifest = json.loads((pool_dir / "ordinary_manifest.json").read_text(encoding="utf-8"))
        digest = pool_content_hash(pool)
        if manifest.get("branch") != "ordinary" or manifest.get("pool_hash") != digest:
            raise PipelineError("Ordinary pool does not match its STaR manifest")
        splits = star_root / "splits" / "seed_train.jsonl"
        questions = {r["problem_id"]: r["question"] for r in read_jsonl(splits)}
        rows = []
        for row in pool:
            if row["problem_id"] not in questions or row.get("verification_status") != "correct" or row.get("used_gold_hint") is not False:
                raise PipelineError(f"Invalid ordinary seed_train trajectory: {row['trajectory_id']}")
            rows.append({**row, "question": questions[row["problem_id"]]})
        provenance = {"kind": "ordinary_pool", "pool_hash": digest, "source": str(pool_dir.resolve()),
                      "split_sha256": sha256_file(splits)}

    candidates = []
    ids = set()
    for row in rows:
        if any(row.get(field) is None or not str(row[field]).strip() for field in FIELDS):
            raise PipelineError("Missing candidate field in input")
        tid, pid = row["trajectory_id"], row["problem_id"]
        if tid in ids or not pid.startswith("gsm8k-train-"):
            raise PipelineError(f"Duplicate trajectory or unexpected split: {tid}")
        ids.add(tid)
        entry = {field: row[field] for field in FIELDS}
        entry["completion_token_count"] = int(entry["completion_token_count"])
        if entry["completion_token_count"] < 1:
            raise PipelineError(f"Invalid completion length: {tid}")
        candidates.append(entry)
    return candidates, provenance


def draw_sample(rows, design, example):
    seed = design["sampling"]["seed"]
    per_stratum = design["sampling"]["per_stratum"]
    by_problem = {}
    seen_questions = {}
    example_question = normalize_problem(example["question"])
    for row in sorted(rows, key=lambda r: (stable_seed(seed, r["trajectory_id"]), r["trajectory_id"])):
        pid = row["problem_id"]
        question = normalize_problem(row["question"])
        if pid == example["problem_id"] or question == example_question:
            continue
        if seen_questions.setdefault(question, pid) != pid:
            raise PipelineError("Identical question text has multiple problem IDs")
        if pid in by_problem and normalize_problem(by_problem[pid]["question"]) != question:
            raise PipelineError(f"Inconsistent question text: {pid}")
        by_problem.setdefault(pid, row)
    ranked = sorted(by_problem.values(), key=lambda r: (r["completion_token_count"], r["problem_id"]))
    sample = []
    strata = []
    for index, label in enumerate(("short", "medium", "long")):
        group = ranked[len(ranked) * index // 3 : len(ranked) * (index + 1) // 3]
        if len(group) < sum(per_stratum.values()):
            raise PipelineError(f"Too few distinct problems in {label} stratum")
        strata.append({"stratum": label, "n": len(group), "min_tokens": group[0]["completion_token_count"],
                       "max_tokens": group[-1]["completion_token_count"]})
        group.sort(key=lambda r: stable_seed(seed, "sample", r["problem_id"]))
        offset = 0
        for phase in ("pilot", "confirmation"):
            count = per_stratum[phase]
            for row in group[offset : offset + count]:
                sample.append({"phase": phase, "stratum": label, **row})
            offset += count
    return sample, strata


def worked_items(example):
    items, keys = [], {}
    prefix = []

    def add(name, task, gold, use):
        context = "\n".join(prefix)
        prompt = f"Problem: {example['question']}\n"
        if context:
            prompt += f"Completed work:\n{context}\n"
        prompt += f"Task: {task}\nEnd with #### followed by the numeric answer."
        items.append({"trajectory_id": example["trajectory_id"], "item_id": name, "state": f"H{len(prefix)}",
                      "analysis_use": use, "prompt": prompt})
        keys[name] = gold

    remaining = "Solve the original problem using the available information."
    add("R0", remaining, example["final_answer"], "primary")
    for index, block in enumerate(example["blocks"], 1):
        add(f"L{index}", block["task"], block["answer"], "primary")
        prefix.append(block["text"])
        add(f"R{index}", remaining, example["final_answer"], block["remaining_use"])
    return items, keys


def prepare(batch_id: str, outputs_root: Path, review_csv: Path | None, star_root: Path | None):
    destination = batch_directory(outputs_root, batch_id)
    if destination.exists():
        raise PipelineError(f"Batch already exists: {destination}")
    protocol = json.loads((PACKAGE / "protocol.json").read_text(encoding="utf-8"))
    example = json.loads((PACKAGE / "worked_example.json").read_text(encoding="utf-8"))
    rows, provenance = load_candidates(review_csv, star_root)
    for row in rows:
        if row["trajectory_id"] == example["trajectory_id"]:
            worked_text = "\n".join(block["text"] for block in example["blocks"])
            if row["question"] != example["question"] or row["reasoning_text"].splitlines() != worked_text.splitlines():
                raise PipelineError("Worked example differs from the source trajectory with the same ID")
    sample, strata = draw_sample(rows, protocol, example)
    items, keys = worked_items(example)
    with new_directory(destination) as stage:
        shutil.copyfile(PACKAGE / "protocol.json", stage / "protocol.json")
        write_csv(stage / "experiment_matrix.csv", protocol["experiment_matrix"])
        write_csv(stage / "annotation_sample.csv", sample)
        write_csv(stage / "example_items.csv", items)
        write_json_atomic(stage / "example_scoring_key.json", {"source": example["trajectory_id"], "numeric_keys": keys,
                          "status": "worked_example_only", "basis": example["scoring_basis"]})
        manifest = {"batch_id": batch_id, "batch_dir": str(destination), "status": "prepared",
                    "source": provenance, "source_rows": len(rows), "strata": strata,
                    "phase_counts": dict(Counter(r["phase"] for r in sample)),
                    "responses_collected": 0, "measurement_verdict": "pending_data",
                    "sample_ids_sha256": sha256_text(canonical_json([r["trajectory_id"] for r in sample])),
                    "files_sha256": {p.name: sha256_file(p) for p in sorted(stage.iterdir())}}
        write_json_atomic(stage / "manifest.json", manifest)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--outputs-root", type=Path, default=PACKAGE.parent / "outputs")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--review-csv", type=Path, help="Historical ordinary pool review export")
    inputs.add_argument("--star-root", type=Path, help="STaR data root containing star/pools and splits")
    args = parser.parse_args()
    print(prepare(args.batch_id, args.outputs_root, args.review_csv, args.star_root))


if __name__ == "__main__":
    main()
