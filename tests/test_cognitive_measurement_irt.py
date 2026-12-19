import csv
import json

import numpy as np
import pytest

from cognitive_measurement.batch import write_csv
from cognitive_measurement.calibrate import calibrate
from cognitive_measurement.irt import fit_rasch
from cognitive_measurement.prepare import PACKAGE, worked_items
from pipeline.common import PipelineError


def test_rasch_recovers_logit_scale_and_joint_uncertainty():
    rng = np.random.default_rng(120)
    theta = np.linspace(-1.8, 1.8, 8)
    b = np.linspace(-2, 2, 41)
    probs = 1 / (1 + np.exp(b - theta[:, None]))
    n = rng.integers(20, 60, size=probs.shape)
    y = rng.binomial(n, probs)
    fit = fit_rasch(y, n)
    assert abs(fit.theta.mean()) < 1e-12
    assert np.max(np.abs(fit.theta - theta)) < 0.2
    assert np.corrcoef(fit.difficulty, b)[0, 1] > 0.98
    p = 1 / (1 + np.exp(fit.difficulty - fit.theta[:, None]))
    residual = n * p - y
    np.testing.assert_allclose(residual.sum(0), fit.difficulty / 4, atol=1e-7)
    g = residual.sum(1) + fit.theta / 4
    np.testing.assert_allclose(g - g.mean(), 0, atol=1e-7)
    # Independent dense constrained information inverse for the small reference case.
    design = np.eye(len(theta) + len(b))
    gradients = design[:len(theta), None, :] - design[None, len(theta):, :]
    hessian = np.einsum("ij,ija,ijb->ab", n * p * (1 - p), gradients, gradients) + design / 4
    cov = np.linalg.inv(hessian)
    constraint = np.r_[np.ones(len(theta)), np.zeros(len(b))]
    direction = cov @ constraint
    cov -= np.outer(direction, direction) / (constraint @ direction)
    np.testing.assert_allclose(np.r_[fit.theta_se, fit.difficulty_se]**2, np.diag(cov))
    delta, se = fit.difficulty_drop(30, 3)
    contrast = design[len(theta) + 30] - design[len(theta) + 3]
    assert delta > 2
    assert se**2 == pytest.approx(contrast @ cov @ contrast)


def test_missing_and_extreme_items_and_unlinked_panels():
    fit = fit_rasch([[0, 0, 0, 1], [0, 0, 4, 2]], [[2, 0, 0, 2], [0, 2, 4, 2]])
    assert np.isfinite(fit.difficulty).all()
    assert fit.difficulty[2] < fit.difficulty[1]
    with pytest.raises(PipelineError, match="Disconnected"):
        fit_rasch([[1, 0], [0, 1]], [[2, 0], [0, 2]])
    with pytest.raises(PipelineError, match="counts"):
        fit_rasch([[1, 0], [0, 7]], [[2, 1], [1, 3]])


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_existing_item_schema_scored_responses_to_batch_outputs(tmp_path):
    batch_id = "test_observations"
    batch = tmp_path / "cognitive_measurement" / batch_id
    batch.mkdir(parents=True)
    example = json.loads((PACKAGE / "worked_example.json").read_text(encoding="utf-8"))
    items, _ = worked_items(example)
    write_csv(batch / "items.csv", items)
    responses = []
    for i, model in enumerate(("weak", "medium", "strong")):
        for repeat in range(3):
            for item in items:
                score = int(i + repeat >= (4 if item["item_id"] == "R0" else 2))
                responses.append({"batch_id": batch_id, "item_id": item["item_id"], "model_id": model,
                                  "repeat_id": repeat, "is_correct": "" if item["item_id"] == "L2" else score})
    write_csv(batch / "responses.csv", responses)
    out = calibrate(batch_id, tmp_path)
    report = json.loads((out / "fit_summary.json").read_text(encoding="utf-8"))
    assert report["scored_primary_responses"] == 45
    assert report["unscored_response_rows"] == report["scored_excluded_responses"] == 9
    params = {r["item_id"]: r for r in read_csv(out / "item_parameters.csv")}
    assert params["R3"]["b"] == params["L2"]["b"] == ""
    blocks = read_csv(out / "block_diagnostics.csv")
    assert float(blocks[0]["delta_b"]) > 0
    assert float(blocks[0]["paired_accuracy_gain"]) > 0
    assert blocks[-1]["delta_b"] == "" and "copy_control_only" in blocks[-1]["status"]
    abilities = {r["model_id"]: float(r["theta"]) for r in read_csv(out / "abilities.csv")}
    assert abilities["strong"] > abilities["medium"] > abilities["weak"]
    with pytest.raises(PipelineError, match="already exists"):
        calibrate(batch_id, tmp_path)


@pytest.mark.parametrize("bad", ["wrong_batch", "duplicate", "unverifiable_with_score"])
def test_reject_invalid_response_without_publishing(tmp_path, bad):
    items = tmp_path / "items.csv"
    responses = tmp_path / "responses.csv"
    write_csv(items, [{"trajectory_id": "t", "item_id": "opaque", "task_type": "R",
                       "block_index": 0, "analysis_use": "primary"}])
    row = {"batch_id": "other" if bad == "wrong_batch" else "b", "item_id": "opaque", "model_id": "m",
           "repeat_id": 0, "is_correct": 1, "verification_status": "unverifiable" if bad == "unverifiable_with_score" else "correct"}
    write_csv(responses, [row, row] if bad == "duplicate" else [row])
    with pytest.raises(PipelineError):
        calibrate("b", tmp_path, items, responses)
    assert not (tmp_path / "cognitive_measurement/b").exists()
