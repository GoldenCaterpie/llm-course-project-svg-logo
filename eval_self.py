from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward import score_svg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SVGs from the base model or a LoRA adapter and score them."
    )
    parser.add_argument(
        "--model",
        default=r".\models\gemma-3-270m-it",
        help="Base model directory.",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional LoRA checkpoint directory. Omit this for the base model.",
    )
    parser.add_argument(
        "--dataset",
        default=r".\logo-detailed-prompt\valid.jsonl",
        help="Validation JSONL file.",
    )
    parser.add_argument(
        "--name",
        default="base",
        help="Name used for the output directory.",
    )
    parser.add_argument(
        "--output-root",
        default=r".\evaluation",
        help="Directory that stores generated outputs and results.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=3072,
        help="Maximum number of newly generated tokens.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N samples. Useful for a smoke test.",
    )
    return parser.parse_args()


def load_dataset(path: Path, limit: int | None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            sample = json.loads(line)
            samples.append(sample)

            if limit is not None and len(samples) >= limit:
                break

    return samples


def split_messages(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], str, str]:
    """
    Return:
      - system + user messages used as model input
      - user prompt used by reward.py
      - reference SVG, stored only for later inspection
    """
    input_messages: list[dict[str, str]] = []
    user_prompt = ""
    reference_svg = ""

    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")

        if role in {"system", "user"}:
            input_messages.append(
                {
                    "role": role,
                    "content": content,
                }
            )

        if role == "user" and not user_prompt:
            user_prompt = content

        if role == "assistant":
            reference_svg = content

    return input_messages, user_prompt, reference_svg


def load_model(
    model_path: str,
    adapter_path: str | None,
) -> tuple[Any, Any]:
    print("Loading tokenizer:", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Loading base model in bfloat16:", model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
    )
    model = model.to("cuda")

    if adapter_path:
        from peft import PeftModel

        print("Loading LoRA adapter:", adapter_path)
        model = PeftModel.from_pretrained(
            model,
            adapter_path,
        )

    model.eval()
    return tokenizer, model


def generate_one(
    tokenizer: Any,
    model: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
) -> tuple[str, int, float]:
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    model_inputs = {
        key: value.to("cuda")
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }

    prompt_tokens = model_inputs["input_ids"].shape[-1]

    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    stop_token_ids = [tokenizer.eos_token_id]

    if (
        isinstance(end_of_turn_id, int)
        and end_of_turn_id >= 0
        and end_of_turn_id != tokenizer.unk_token_id
        and end_of_turn_id not in stop_token_ids
    ):
        stop_token_ids.append(end_of_turn_id)

    start_time = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=stop_token_ids,
            pad_token_id=tokenizer.pad_token_id,
        )

    elapsed = time.perf_counter() - start_time
    new_ids = generated[0, prompt_tokens:]
    output_text = tokenizer.decode(
        new_ids,
        skip_special_tokens=True,
    )
    generated_tokens = int(new_ids.numel())

    return output_text, generated_tokens, elapsed


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [item["reward"]["total"] for item in results]
    breakdown_keys = [
        "structure_and_safety",
        "content_and_geometry",
        "prompt_fidelity",
        "complexity_and_degeneration",
    ]

    cap_counter: Counter[str] = Counter()
    complete_count = 0
    parse_ok_count = 0

    for item in results:
        reward = item["reward"]
        extraction = reward["details"].get("extraction", {})

        if extraction.get("svg") is not None:
            complete_count += 1

        if (
            extraction.get("svg") is not None
            and "parse_error" not in reward["details"]
        ):
            parse_ok_count += 1

        for cap in reward.get("caps_applied", []):
            cap_counter[cap["reason"]] += 1

    summary = {
        "samples": len(results),
        "mean_reward": statistics.mean(scores) if scores else 0.0,
        "median_reward": statistics.median(scores) if scores else 0.0,
        "min_reward": min(scores) if scores else 0.0,
        "max_reward": max(scores) if scores else 0.0,
        "complete_svg_rate": complete_count / len(results) if results else 0.0,
        "xml_parse_rate": parse_ok_count / len(results) if results else 0.0,
        "mean_breakdown": {
            key: statistics.mean(
                item["reward"]["breakdown"][key]
                for item in results
            )
            if results
            else 0.0
            for key in breakdown_keys
        },
        "cap_reasons": dict(cap_counter),
        "total_generated_tokens": sum(
            item["generation"]["generated_tokens"]
            for item in results
        ),
        "total_generation_seconds": sum(
            item["generation"]["seconds"]
            for item in results
        ),
    }

    return summary


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset)
    output_dir = Path(args.output_root) / args.name
    raw_dir = output_dir / "raw_outputs"
    svg_dir = output_dir / "extracted_svgs"

    raw_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    samples = load_dataset(
        dataset_path,
        args.limit,
    )

    tokenizer, model = load_model(
        args.model,
        args.adapter,
    )

    results: list[dict[str, Any]] = []

    print()
    print(f"Evaluating {len(samples)} samples")
    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")

    print("Decoding: greedy (do_sample=False)")
    print("max_new_tokens:", args.max_new_tokens)
    print(
        "stop_token_ids:",
        [tokenizer.eos_token_id, end_of_turn_id],
        "(<eos>, <end_of_turn>)",
    )
    print("pad_token_id:", tokenizer.pad_token_id)
    print()

    for index, sample in enumerate(samples, start=1):
        input_messages, prompt, reference_svg = split_messages(
            sample["messages"]
        )

        print(f"[{index:02d}/{len(samples):02d}] generating...", end="", flush=True)

        output, generated_tokens, seconds = generate_one(
            tokenizer=tokenizer,
            model=model,
            messages=input_messages,
            max_new_tokens=args.max_new_tokens,
        )

        reward = score_svg(
            prompt,
            output,
        )

        raw_path = raw_dir / f"{index:03d}.txt"
        raw_path.write_text(
            output,
            encoding="utf-8",
        )

        extracted_svg = (
            reward["details"]
            .get("extraction", {})
            .get("svg")
        )

        extracted_svg_path = None

        if extracted_svg:
            svg_path = svg_dir / f"{index:03d}.svg"
            svg_path.write_text(
                extracted_svg,
                encoding="utf-8",
            )
            extracted_svg_path = str(svg_path)

        result = {
            "index": index,
            "prompt": prompt,
            "reference_svg": reference_svg,
            "model_output": output,
            "reward": reward,
            "generation": {
                "generated_tokens": generated_tokens,
                "seconds": seconds,
                "tokens_per_second": (
                    generated_tokens / seconds
                    if seconds > 0
                    else 0.0
                ),
            },
            "files": {
                "raw_output": str(raw_path),
                "extracted_svg": extracted_svg_path,
            },
        }
        results.append(result)

        print(
            f" reward={reward['total']:.2f},"
            f" tokens={generated_tokens},"
            f" time={seconds:.2f}s"
        )

        # Save after every sample so an interrupted run still keeps progress.
        partial_payload = {
            "run": {
                "name": args.name,
                "model": args.model,
                "adapter": args.adapter,
                "dataset": args.dataset,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
            "summary": build_summary(results),
            "results": results,
        }

        (output_dir / "results.json").write_text(
            json.dumps(
                partial_payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    summary = build_summary(results)

    print()
    print("Evaluation summary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print()
    print("Saved to:", output_dir / "results.json")


if __name__ == "__main__":
    main()
