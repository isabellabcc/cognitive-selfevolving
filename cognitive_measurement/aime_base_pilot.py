"""Prepare and run the paired AIME 2024 generator pilot."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import yaml

from pipeline.common import (
    PipelineError, config_hash, sha256_file, stable_seed, utc_now, write_json_atomic,
)
from pipeline.generate import TransformersBackend
from .batch import batch_directory, new_directory, write_csv


PROMPT_VERSION = "aime24_base_v1"
SOLUTION_CUE = "\n\nSolution:\n"
URL_PATTERN = re.compile(r"/2024_AIME_(I|II)_Problems/Problem_(\d{1,2})/?$")
ANSWER_PARSER_VERSION = "aime_final_v3"
ANSWER_LINE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:✅[ \t]*)?(?:\*\*)?(?:final[ \t]+)?answer[ \t]*:"
    r"[ \t]*(?:\*\*)?(.*)$", re.IGNORECASE,
)
LEGACY_ANSWER_LINE = re.compile(r"^[ \t]*####[ \t]+(?=[\d$\\*+-])(.*)$")
FINAL_PHRASE = re.compile(r"(?i)\b(?:the\s+)?(?:final\s+)?answer\s*(?:is\b\s*:?|:)\s*(.*)$")
AIME_SUM_ANSWER = re.compile(r"(?:m\s*\+\s*n|q\s*\+\s*r)\s*=\s*([0-9]{1,3})", re.IGNORECASE)
MINUTE_UNIT = r"(?:\\text\s*\{\s*minutes?\s*\}|minutes?\b)"
BOXED_VALUE = rf"\\(?:boxed|fbox)\s*\{{\s*([0-9]{{1,3}})\s*(?:{MINUTE_UNIT}\s*)?\}}"
TERMINAL_BOX = re.compile(BOXED_VALUE + rf"(?:\s*(?:\$\$?|\\[)\]]|\*\*|\.|{MINUTE_UNIT}))*\s*$", re.IGNORECASE)
FINAL_SECTION_BOX = re.compile(BOXED_VALUE, re.IGNORECASE)
TRAILING_MINUTES = re.compile(rf"\s*{MINUTE_UNIT}$", re.IGNORECASE)
CODE_FENCE = re.compile(r"(?ms)^[ \t]*\x60\x60\x60[^\n]*\n.*?(?:^[ \t]*\x60\x60\x60[^\n]*(?:\n|$)|\Z)")
WRAPPERS = (
    r"\$+\s*(.*?)\s*\$+", r"\\\(\s*(.*?)\s*\\\)", r"\\\[\s*(.*?)\s*\\\]",
    r"\\(?:boxed|fbox)\s*\{\s*(.*?)\s*\}", r"\*\*\s*(.*?)\s*\*\*",
)
FIELDS = (
    "trajectory_id", "problem_id", "model_id", "model_revision", "repeat_id", "seed",
    "prompt", "raw_completion", "final_text", "prediction", "parse_status", "is_correct",
    "finish_reason", "prompt_token_count", "completion_token_count", "sft_token_count",
    "sft_fits", "generation_status", "error",
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def select_problems(records, sampling, exclude_asymptote):
    all_ids = set()
    groups = defaultdict(list)
    for row in records:
        match = URL_PATTERN.search(row["url"])
        if not match:
            raise PipelineError(f"Unexpected AIME 2024 source URL: {row['url']}")
        form, number = match[1], int(match[2])
        problem_id = f"aime-2024-{form}-{number:02}"
        question = row["problem"].strip()
        answer = str(row["answer"])
        if problem_id in all_ids or not (1 <= number <= 15 and question and re.fullmatch(r"[0-9]{1,3}", answer)):
            raise PipelineError(f"Duplicate or invalid problem: {problem_id}")
        all_ids.add(problem_id)
        if exclude_asymptote and "[asy]" in question.lower():
            continue
        stratum = f"{form}_{(number - 1) // 5 + 1}"
        groups[stratum].append({
            "problem_id": problem_id, "stratum": stratum, "form": form,
            "number": number, "question": question, "source_url": row["url"], "answer": int(answer),
        })
    if len(all_ids) != 30:
        raise PipelineError("Expected all 30 problems from AIME 2024 I and II")
    selected = []
    for stratum in (f"{form}_{tier}" for form in ("I", "II") for tier in range(1, 4)):
        n = sampling["problems_per_stratum"]
        if len(groups[stratum]) < n:
            raise PipelineError(f"Fewer than {n} eligible questions in {stratum}")
        ranked = sorted(groups[stratum], key=lambda x: (stable_seed(sampling["seed"], x["problem_id"]), x["problem_id"]))
        selected.extend(ranked[:n])
    return selected


def prepare_batch(path, config_path, dataset_csv):
    if path.exists():
        raise PipelineError(f"Output already exists: {path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sampling = config["sampling"]
    if not (1 <= sampling["problems_per_stratum"] <= 5 and sampling["repeats_per_problem"] >= 1
            and sampling["max_new_tokens"] > 0 and sampling["temperature"] > 0 and 0 < sampling["top_p"] <= 1
            and config["decision"]["max_sft_sequence_length"] > 0 and config["decision"]["bootstrap_draws"] > 0):
        raise PipelineError("Invalid pilot sample size, decoding budget or SFT settings")
    models = config["models"]
    if len(models) != 2 or len({m["id"] for m in models}) != 2 or any(
        not re.fullmatch(r"[0-9a-f]{40}", m["revision"]) or m["prompt_style"] not in {"completion", "chat"}
        for m in models
    ):
        raise PipelineError("The paired pilot requires two distinct, pinned model revisions and valid prompt styles")
    dataset = config["dataset"]
    source = dict(dataset)
    if dataset_csv:
        source.update(local_csv=str(dataset_csv.resolve()), sha256=sha256_file(dataset_csv))
        rows = read_csv(dataset_csv)
    else:
        from datasets import DownloadConfig, load_dataset

        rows = load_dataset(
            dataset["repo_id"], revision=dataset["revision"], split=dataset["split"],
            download_config=DownloadConfig(local_files_only=config["runtime"]["local_files_only"]),
        )
    problems = select_problems(rows, sampling, dataset["exclude_asymptote"])
    with new_directory(path) as stage:
        (stage / "private").mkdir()
        gold = {p["problem_id"]: p.pop("answer") for p in problems}
        write_csv(stage / "problems.csv", problems)
        write_json_atomic(stage / "private" / "scoring_keys.json", gold)
        write_json_atomic(stage / "manifest.json", {
            "batch_id": path.name, "created_at": utc_now(), "prompt_version": PROMPT_VERSION,
            "config": config, "config_sha256": config_hash(config), "dataset_source": source,
            "problems_sha256": sha256_file(stage / "problems.csv"),
            "keys_sha256": sha256_file(stage / "private" / "scoring_keys.json"),
            "planned_generations": len(problems) * sampling["repeats_per_problem"] * len(models),
        })


def read_batch(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if (manifest["batch_id"] != path.name or manifest["prompt_version"] != PROMPT_VERSION
            or manifest["config_sha256"] != config_hash(config)
            or manifest["problems_sha256"] != sha256_file(path / "problems.csv")
            or manifest["keys_sha256"] != sha256_file(path / "private" / "scoring_keys.json")):
        raise PipelineError("Batch inputs differ from the frozen manifest")
    return manifest, read_csv(path / "problems.csv")


def planned_tasks(manifest, problems):
    sampling = manifest["config"]["sampling"]
    for model in manifest["config"]["models"]:
        for problem in problems:
            pid = problem["problem_id"]
            for repeat in range(1, sampling["repeats_per_problem"] + 1):
                seed = stable_seed(sampling["seed"], pid, repeat)
                yield model, problem, repeat, seed, f"{manifest['batch_id']}:{model['id']}:{pid}:{repeat}"


def answer_number(text):
    while True:
        text = TRAILING_MINUTES.sub("", text.strip().rstrip(".").strip()).strip()
        inner = next((m[1] for pattern in WRAPPERS if (m := re.fullmatch(pattern, text))), None)
        if inner is None:
            equation = AIME_SUM_ANSWER.fullmatch(text)
            if equation:
                return int(equation[1])
            return int(text) if re.fullmatch(r"[0-9]{1,3}", text) else None
        text = inner


def score_answer(raw, reason):
    # Ignore tentative answers inside DeepSeek's reasoning section when it is delimited.
    visible = CODE_FENCE.sub("", raw.rsplit("</think>", 1)[-1])
    lines = visible.splitlines(keepends=True)
    submitted = []
    final_section = None
    for i, line in enumerate(lines):
        if reason == "length" and not line.endswith(("\r", "\n")):
            continue
        label = ANSWER_LINE.match(line)
        if label:
            if label[1].strip():
                submitted.append(label[1].strip())
            else:
                final_section = i + 1
            continue
        legacy = LEGACY_ANSWER_LINE.match(line)
        if legacy:
            submitted.append(legacy[1].strip())
    if lines and (reason != "length" or visible.endswith(("\r", "\n"))):
        # Accept a display box on the last lines or a box at the end of a prose conclusion.
        box = TERMINAL_BOX.search(visible)
        last = visible.strip().splitlines()[-1] if visible.strip() else ""
        phrase = FINAL_PHRASE.search(last)
        if box:
            submitted.append(box[1])
        elif final_section is not None:
            submitted.extend(m[1] for m in FINAL_SECTION_BOX.finditer("".join(lines[final_section:])))
        elif not submitted and phrase:
            submitted.append(phrase[1])
        elif not submitted and reason == "eos" and answer_number(visible) is not None:
            submitted.append(visible.strip())
    if not submitted:
        return "", None, "missing_final"
    predictions = {answer_number(item) for item in submitted}
    if len(predictions) > 1:
        return " | ".join(submitted), None, "conflicting_final"
    prediction = predictions.pop()
    return submitted[-1], prediction, "ok" if prediction is not None else "malformed_final"


class AimeBackend(TransformersBackend):
    def stopping_criteria(self, prompt_length):
        return None

    def render_prompt(self, question, prompt_style):
        body = (
            f"Question:\n{question}\n\n"
            "Solve the problem step by step without tools. End with a separate line "
            "in the format Final answer: <integer from 0 to 999>."
        )
        if prompt_style == "chat":
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
            )
        return body + SOLUTION_CUE

    def sft_token_count(self, prompt, completion):
        # Matches pipeline.sft's separate prompt/completion encoding and EOS rule.
        completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
        eos = self.tokenizer.eos_token_id
        return len(self.tokenizer.encode(prompt, add_special_tokens=False)) + len(completion_ids) + int(
            eos is not None and (not completion_ids or completion_ids[-1] != eos)
        )


@contextmanager
def batch_lock(path):
    lock = path / ".active"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise PipelineError(f"Batch is already in use ({lock})") from exc
    try:
        yield
    finally:
        lock.rmdir()


def generate_batch(path, backend_factory=AimeBackend):
    import gc

    manifest, problems = read_batch(path)
    config = manifest["config"]
    gold = json.loads((path / "private" / "scoring_keys.json").read_text(encoding="utf-8"))
    output = path / "generations.csv"
    with batch_lock(path):
        rows = {row["trajectory_id"]: row for row in read_csv(output)} if output.exists() else {}
        loaded_id = None
        backend = None
        for model, problem, repeat, seed, tid in planned_tasks(manifest, problems):
            if rows.get(tid, {}).get("generation_status") == "completed":
                continue
            model_id = model["id"]
            if loaded_id != model_id:
                del backend
                gc.collect()
                backend = backend_factory({
                    "model": {**config["runtime"], **model},
                    "sampling": {**config["sampling"], "do_sample": True, "top_k": 0},
                })
                if backend.model_revision != model["revision"]:
                    raise PipelineError(f"Loaded revision for {model_id} differs from the frozen revision")
                loaded_id = model_id
            prompt = backend.render_prompt(problem["question"], model["prompt_style"])
            record = {
                "trajectory_id": tid, "problem_id": problem["problem_id"], "model_id": model_id,
                "model_revision": backend.model_revision, "repeat_id": repeat, "seed": seed, "prompt": prompt,
            }
            try:
                result = backend.generate(prompt, seed, config["sampling"]["max_new_tokens"])
            except RuntimeError as exc:
                record.update(generation_status="generation_error", error=str(exc))
            else:
                completion = result["raw_completion"]
                final, prediction, parse_status = score_answer(completion, result["finish_reason"])
                sft_tokens = backend.sft_token_count(prompt, completion)
                record.update(
                    result, final_text=final, prediction=prediction, parse_status=parse_status,
                    is_correct=int(prediction == gold[problem["problem_id"]]), sft_token_count=sft_tokens,
                    sft_fits=int(bool(completion.strip()) and result["finish_reason"] != "length"
                                 and sft_tokens <= config["decision"]["max_sft_sequence_length"]),
                    generation_status="completed",
                )
            rows[tid] = record
            write_csv(output, rows.values(), FIELDS)
            print(f"{tid} {record['generation_status']}", flush=True)


def main():
    from .aime_pilot_summary import summarize_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-id", required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("prepare", help="sample and freeze the batch")
    prepare.add_argument("--config", type=Path, default=Path("configs/aime2024_base_pilot.yaml"))
    prepare.add_argument("--dataset-csv", type=Path, help="optional local AIME 2024 export")
    stages.add_parser("generate", help="run or resume planned generations")
    stages.add_parser("summarize", help="score stored outputs and write the generator yield and decision")
    args = parser.parse_args()
    try:
        path = batch_directory(args.outputs_root, args.batch_id)
        if args.stage == "prepare":
            prepare_batch(path, args.config, args.dataset_csv)
        elif args.stage == "generate":
            generate_batch(path)
        else:
            summarize_batch(path)
    except (PipelineError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")
    print(path)


if __name__ == "__main__":
    main()
