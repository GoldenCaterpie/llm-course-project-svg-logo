from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 Gemma 聊天模板后的总 token 长度筛选 SVG 训练样本。"
    )
    parser.add_argument("--model", default="./models/gemma-3-270m-it")
    parser.add_argument("--input", default="./logo-detailed-prompt/train.jsonl")
    parser.add_argument("--output", default="./analysis/train_len1600.jsonl")
    parser.add_argument("--max-tokens", type=int, default=1600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    kept_lines = []
    all_lengths = []
    kept_lengths = []
    dropped_lengths = []

    for line_number, line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue

        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"第 {line_number} 行缺少有效 messages")

        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )

        token_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        length = len(token_ids)
        all_lengths.append(length)

        if length <= args.max_tokens:
            kept_lines.append(json.dumps(record, ensure_ascii=False))
            kept_lengths.append(length)
        else:
            dropped_lengths.append(length)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "max_tokens": args.max_tokens,
        "total_samples": len(all_lengths),
        "kept_samples": len(kept_lines),
        "dropped_samples": len(dropped_lengths),
        "kept_ratio": round(len(kept_lines) / len(all_lengths), 4) if all_lengths else 0.0,
        "minimum_length": min(all_lengths) if all_lengths else 0,
        "maximum_length": max(all_lengths) if all_lengths else 0,
        "maximum_kept_length": max(kept_lengths) if kept_lengths else None,
        "minimum_dropped_length": min(dropped_lengths) if dropped_lengths else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
