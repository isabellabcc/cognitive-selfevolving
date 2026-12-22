import pytest

from cognitive_measurement.aime_checkpoint_rollout import paired_response_metrics
from cognitive_measurement.aime_checkpoint_validity import perturb
from cognitive_measurement.aime_edit_pilot import (
    DEEPSEEK_PREFILL, PROMPT_END, pair_rejection, render_prompt, rollout_generation_budget, score_response,
)


def test_score_response_recovers_multiline_and_inline_boxes():
    assert score_response("Tentative 1</think>\nFinal answer:\n\\[\n\\boxed{204}\n\\]", "eos", True) == (204, "ok")
    assert score_response(r"The value of \(Q+R\) is \(\boxed{699}\).", "eos", False) == (699, "ok")


def test_score_response_ignores_markdown_headings_and_accepts_explicit_minutes():
    assert score_response("#### Step 1: solve for x\n### Final Answer:\n$$\n\\boxed{204}\n$$\n"
                          "The walk takes her **204 minutes**.", "eos", False) == (204, "ok")
    assert score_response(r"The walk will take \boxed{204} minutes.", "eos", False) == (204, "ok")
    assert score_response(r"**Answer:** $ \boxed{204} $ minutes.", "eos", False) == (204, "ok")
    assert score_response(r"\[\boxed{802}. \]", "eos", False) == (802, "ok")
    assert score_response(r"\[\boxed{27 \text{ minutes}}\]", "eos", False) == (27, "ok")
    assert score_response(r"The final answer is \boxed{1008}.", "eos", False) == (None, "malformed_final")


def test_base_completion_cue_is_opt_in_for_new_batches():
    prompt = "Question:\nSolve for x.\nPartial reasoning:\n" + PROMPT_END
    assert render_prompt(prompt, "completion", None) == prompt
    assert render_prompt(prompt, "completion_solution", None) == prompt + "\n\nSolution:\n"


def test_rollout_uses_one_generation_limit_for_all_prefixes_of_a_model():
    class FakeTokenizer:
        def encode(self, prompt, add_special_tokens):
            assert not add_special_tokens
            return prompt.split()

    model = {"id": "model", "revision": "pinned", "context_window": 8, "prompt_style": "completion"}
    items = [{"item_id": "early", "prompt": "one two"}, {"item_id": "late", "prompt": "one two three four five"}]
    budget = rollout_generation_budget(model, items, FakeTokenizer(), requested=6)
    assert budget["longest_prompt_item_id"] == "late"
    assert budget["longest_prompt_tokens"] == 5
    assert budget["effective_max_new_tokens"] == 3


def test_deepseek_prefill_preserves_the_exact_breakpoint_in_the_assistant_turn():
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert [message["role"] for message in messages] == ["user"]
            return "<｜User｜>" + messages[0]["content"] + "<｜Assistant｜><think>\n"

    tokenizer = FakeTokenizer()
    r0 = "Question:\nSolve a problem.\nPartial reasoning:\n" + PROMPT_END
    prefix = "We already found t = 24 minutes.\n\nTherefore t = 24 minutes.\n\n"
    clean = {"prompt": r0.removesuffix(PROMPT_END) + prefix + PROMPT_END}
    variant = perturb(clean)
    baseline = render_prompt(r0, "chat", tokenizer)
    assert render_prompt(r0, DEEPSEEK_PREFILL, tokenizer) == baseline
    assert render_prompt(clean["prompt"], DEEPSEEK_PREFILL, tokenizer) == baseline + prefix
    assert render_prompt(variant["prompt"], DEEPSEEK_PREFILL, tokenizer) == (
        baseline + prefix.replace("Therefore t = 24", "Therefore t = 34")
    )


def test_rollout_can_raise_only_the_target_items_budget():
    class FakeTokenizer:
        def encode(self, prompt, add_special_tokens):
            return prompt.split()

    model = {"id": "model", "revision": "pinned", "context_window": 12, "prompt_style": "completion"}
    items = [{"item_id": "r0-long", "prompt": "one two"}, {"item_id": "late", "prompt": "one two three four five"}]
    budget = rollout_generation_budget(model, items, FakeTokenizer(), 6, {"r0-long": 11})
    assert budget["effective_max_new_tokens"] == 6
    assert budget["item_overrides"] == {"r0-long": {"requested_new_tokens": 11, "effective_max_new_tokens": 10}}


def test_rollout_keeps_truncations_separate_from_completed_wrong_answers():
    right = {"is_correct": "1", "parse_status": "ok"}
    wrong = {"is_correct": "0", "parse_status": "ok"}
    cutoff = {"is_correct": "0", "parse_status": "length_cutoff"}
    stats = paired_response_metrics([(right, cutoff), (cutoff, right), (right, wrong)])
    assert stats["pass_rate_difference"] == pytest.approx(1 / 3)
    assert stats["not_cutoff_difference"] == 1
    assert stats["both_not_cutoff_pairs"] == 1
    assert stats["cutoff_sensitivity_lower"] == 0
    assert stats["cutoff_sensitivity_upper"] == pytest.approx(2 / 3)


def test_score_response_reads_explicit_aime_sum_equations():
    assert score_response(r"Final answer: \(m + n = 33\).", "eos", False) == (33, "ok")
    assert score_response("Therefore, the answer is Q + R = 804.", "eos", False) == (804, "ok")
    assert score_response("The final answer is: 10", "eos", False) == (10, "ok")
    assert score_response(r"Final answer: \(m + n = 25 + 8\).", "eos", False) == (None, "malformed_final")
    assert score_response("I need the sum; m + n = 33 might be one candidate.", "eos", False) == (None, "missing_final")


def test_score_response_distinguishes_failed_outputs():
    assert score_response("Final answer: 204\n" + r"\boxed{1}", "eos", False) == (None, "conflicting_final")
    assert score_response("Final answer: 33", "length", False) == (None, "length_cutoff")
    assert score_response("Final answer: 33", "eos", True) == (None, "unfinished_reasoning")
    assert score_response("Here is my code:\n" + chr(96) * 3 + "\nFinal answer: 42\n" + chr(96) * 3,
                          "eos", False) == (None, "missing_final")


def test_pair_gate_accepts_an_exact_deletion_and_excludes_answer_leakage():
    prefix = "First derive x.\nThen solve the equation."
    completion = prefix + "\nFinal answer: 42"
    start = len("First derive x.\n")
    end = len(prefix)
    pair = {
        "pair_id": "P", "problem_id": "problem", "trajectory_id": "trajectory",
        "retain_item_id": "keep", "delete_item_id": "drop",
        "span_start": str(start), "span_end": str(end), "checkpoint_end": str(end),
        "deleted_text": prefix[start:end],
    }
    template = "Question:\nSolve for x.\nPartial reasoning:\n"
    items = {
        item_id: {
            "problem_id": "problem", "trajectory_id": "trajectory", "pair_id": "P",
            "collection_role": "paired_pilot", "condition": condition,
            "prompt": template + content + PROMPT_END,
        }
        for item_id, condition, content in (("keep", "retain", prefix), ("drop", "delete", prefix[:start]))
    }
    trajectory = {
        "problem_id": "problem", "question": "Solve for x.", "sft_fits": "1", "raw_completion": completion,
        "near_answer_start": str(end), "explicit_answer_start": str(end + 1),
    }
    boundaries = {"trajectory": {start, end}}
    keys = {"keep": 42, "drop": 42}
    assert pair_rejection(pair, items, keys, {"trajectory": trajectory}, boundaries) == ""
    items["drop"]["prompt"] = template + "Changed unrelated text." + PROMPT_END
    assert pair_rejection(pair, items, keys, {"trajectory": trajectory}, boundaries) == "prompts_do_not_match_original_edit"
    items["drop"]["prompt"] = template + prefix[:start] + PROMPT_END
    leaking = prefix[:start] + "We get 42 as the final value."
    pair.update(span_end=str(len(leaking)), checkpoint_end=str(len(leaking)), deleted_text=leaking[start:])
    trajectory.update(raw_completion=leaking + "\nFinal answer: 42", near_answer_start=str(len(leaking)),
                      explicit_answer_start=str(len(leaking) + 1))
    boundaries["trajectory"].add(len(leaking))
    items["keep"]["prompt"] = template + leaking + PROMPT_END
    assert pair_rejection(pair, items, keys, {"trajectory": trajectory}, boundaries) == "answer_literal_in_prefix"
