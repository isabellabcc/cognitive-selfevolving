import csv
import json
from pathlib import Path

import pytest

from cognitive_measurement.prepare import FIELDS, PACKAGE, prepare
from pipeline.common import PipelineError, sha256_file, write_json_atomic, write_jsonl_atomic
from pipeline.star_pool import pool_content_hash


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def test_native_pool_and_review_export_prepare_the_same_disjoint_sample(tmp_path):
    example = json.loads((PACKAGE / "worked_example.json").read_text(encoding="utf-8"))
    rows = [
        {"problem_id": f"gsm8k-train-{i}", "trajectory_id": f"t{i}", "question": f"Question {i}?",
         "reasoning_text": f"Step for {i}.", "completion_token_count": i + 1}
        for i in range(153)
    ]
    rows += [{**rows[0], "trajectory_id": "another-trajectory"},
             {**rows[1], "problem_id": example["problem_id"], "question": example["question"],
              "trajectory_id": example["trajectory_id"],
              "reasoning_text": "\n".join(b["text"] for b in example["blocks"])}]
    review = tmp_path / "review.csv"
    with review.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    data_root = tmp_path / "data"
    pool_dir = data_root / "star/pools"
    pool = [{**{k: v for k, v in row.items() if k != "question"},
             "verification_status": "correct", "used_gold_hint": False} for row in rows]
    digest = pool_content_hash(pool)
    write_json_atomic(pool_dir / "ordinary_manifest.json", {"branch": "ordinary", "pool_hash": digest})
    write_jsonl_atomic(pool_dir / "ordinary_correct.jsonl", pool)
    questions = {r["problem_id"]: r["question"] for r in rows}
    write_jsonl_atomic(data_root / "splits/seed_train.jsonl",
                       ({"problem_id": pid, "question": q} for pid, q in questions.items()))

    out = tmp_path / "outputs"
    native = prepare("native", out, None, data_root)
    exported = prepare("exported", out, review, None)
    sample = read_csv(native / "annotation_sample.csv")
    assert sample == read_csv(exported / "annotation_sample.csv")
    assert len({row["problem_id"] for row in sample}) == len(sample) == 120
    assert example["problem_id"] not in {r["problem_id"] for r in sample}
    assert sum(row["phase"] == "pilot" for row in sample) == 24
    manifest = json.loads((native / "manifest.json").read_text(encoding="utf-8"))
    assert native == out / "cognitive_measurement" / "native"
    assert manifest["source"]["pool_hash"] == digest
    assert manifest["measurement_verdict"] == "pending_data"
    assert manifest["responses_collected"] == 0
    for name, value in manifest["files_sha256"].items():
        assert Path(name).suffix in {".json", ".csv"}
        assert sha256_file(native / name) == value
    with pytest.raises(PipelineError, match="already exists"):
        prepare("native", out, review, None)
    write_json_atomic(pool_dir / "ordinary_manifest.json", {"branch": "ordinary", "pool_hash": "stale"})
    with pytest.raises(PipelineError, match="manifest"):
        prepare("stale", out, None, data_root)
    assert not (out / "cognitive_measurement" / "stale").exists()


def test_worked_items_stop_at_the_correct_prefix():
    from cognitive_measurement.prepare import worked_items

    example = json.loads((PACKAGE / "worked_example.json").read_text(encoding="utf-8"))
    items, keys = worked_items(example)
    by_name = {r["item_id"]: r for r in items}
    assert len(items) == 2 * len(example["blocks"]) + 1
    for index, block in enumerate(example["blocks"], 1):
        assert block["text"] not in by_name[f"L{index}"]["prompt"]
        assert block["text"] not in by_name[f"R{index - 1}"]["prompt"]
        assert block["text"] in by_name[f"R{index}"]["prompt"]
        assert keys[f"L{index}"] == block["answer"]
        assert keys[f"R{index}"] == example["final_answer"]
    assert by_name["R3"]["analysis_use"] == "copy_control_only"
