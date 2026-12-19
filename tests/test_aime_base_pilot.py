import json
from pathlib import Path

from cognitive_measurement.aime_base_pilot import (
    generate_batch, prepare_batch, read_csv, score_answer,
)
from cognitive_measurement.aime_pilot_summary import REVIEW_FIELDS, summarize_batch
from cognitive_measurement.batch import write_csv


def test_aime_scoring_distinguishes_final_answers_from_intermediate_numbers():
    assert score_answer("Try 7.\n</think>\nFinal answer: " + r"$\boxed{007}$", "eos")[1] == 7
    assert score_answer("We get 19 as an intermediate result.", "eos")[2] == "missing_final"
    assert score_answer("Final answer: 01\n" + r"\boxed{2}", "eos")[2] == "conflicting_final"
    assert score_answer("Final answer: 12", "length")[2] == "missing_final"
    assert score_answer("Final answer: 001\nExtra", "length")[1] == 1


def test_pilot_freezes_paired_generation_and_requires_agreed_reviews(tmp_path):
    dataset = tmp_path / "dataset.csv"
    write_csv(dataset, [
        {
            "url": f"https://example.com/2024_AIME_{form}_Problems/Problem_{number}",
            "problem": f"Fictional problem {form} #{number}" + (" [asy] illustration" if number == 1 else ""),
            "answer": "007",
        }
        for form in ("I", "II")
        for number in range(1, 16)
    ])
    batch = tmp_path / "pilot"
    config_path = Path(__file__).resolve().parents[1] / "configs" / "aime2024_base_pilot.yaml"
    prepare_batch(batch, config_path, dataset)
    assert len(read_csv(batch / "problems.csv")) == 12
    assert all("[asy]" not in row["question"] for row in read_csv(batch / "problems.csv"))
    calls = []

    class FakeBackend:
        def __init__(self, config):
            self.model_id = config["model"]["id"]
            self.model_revision = config["model"]["revision"]

        def render_prompt(self, question, prompt_style):
            return f"{prompt_style}: {question}"

        def generate(self, prompt, seed, max_new_tokens):
            calls.append((prompt, seed, max_new_tokens))
            answer = "9" if self.model_id.startswith("Qwen/") else "007"
            return {
                "raw_completion": f"Repeat a step.\nFinal answer: {answer}",
                "finish_reason": "eos", "prompt_token_count": 10, "completion_token_count": 12,
            }

        def sft_token_count(self, prompt, completion):
            return 23

    generate_batch(batch, FakeBackend)
    generate_batch(batch, FakeBackend)
    assert len(calls) == 48
    assert [seed for _, seed, _ in calls[:24]] == [seed for _, seed, _ in calls[24:]]
    summarize_batch(batch)
    decision = batch / "generator_decision.json"
    assert json.loads(decision.read_text(encoding="utf-8"))["status"] == "pending_review"
    queue = read_csv(batch / "review_queue.csv")
    assert len(queue) == 24
    reviewers = [tmp_path / f"reviews{i}.csv" for i in range(2)]
    for i, file in enumerate(reviewers):
        write_csv(file, [
            {**row, "reviewer_id": f"reviewer{i}", "editable": "yes", "span_start": 0, "span_end": 14,
             "notes": "The repeat can be removed."}
            for row in queue
        ], REVIEW_FIELDS)
    summarize_batch(batch, reviewers)
    result = json.loads(decision.read_text(encoding="utf-8"))
    assert result["status"] == "selected"
    assert result["selected_model"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    assert result["paired_correct_rate_ci"]["first_minus_second_95"] == [-1.0, -1.0]
