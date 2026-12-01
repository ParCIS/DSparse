import json
import random
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from transformers import PreTrainedTokenizerBase

from sglang.benchmark.datasets.common import BaseDataset, DatasetRow

INFINITEBENCH_DEFAULT_OUTPUT_LEN = 256


@dataclass
class InfiniteBenchDataset(BaseDataset):
    dataset_path: str
    num_requests: int
    fixed_output_len: Optional[int]
    min_context: Optional[int]
    max_context: Optional[int]
    sort_len: bool

    @classmethod
    def from_args(cls, args: Namespace) -> "InfiniteBenchDataset":
        assert not getattr(args, "tokenize_prompt", False), (
            "infinitebench prompts are long real texts; send them as text, "
            "not token ids"
        )
        return cls(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            fixed_output_len=args.sharegpt_output_len,
            min_context=args.infinibench_min_context,
            max_context=args.infinibench_max_context,
            sort_len=args.sort_len,
        )

    def load(
        self, tokenizer: PreTrainedTokenizerBase, model_id=None
    ) -> List[DatasetRow]:
        return sample_infinitebench_requests(
            dataset_path=self.dataset_path,
            num_requests=self.num_requests,
            tokenizer=tokenizer,
            fixed_output_len=self.fixed_output_len,
            min_context=self.min_context,
            max_context=self.max_context,
            sort_len=self.sort_len,
        )


def _resolve_task_files(dataset_path: str) -> List[Path]:
    path = Path(dataset_path)
    if not path.exists():
        raise ValueError(f"InfiniteBench dataset path does not exist: {path}")
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
        if not files:
            raise ValueError(f"No .jsonl files found under: {path}")
        return files
    return [path]


def _is_prebuilt_row(row: Dict[str, Any]) -> bool:
    return "prompt" in row


def _row_output_len(row: Dict[str, Any], fixed_output_len: Optional[int]) -> int:
    if fixed_output_len is not None:
        return fixed_output_len
    candidate = row.get("output_len")
    if candidate is None:
        candidate = row.get("completion_tokens")
    return int(candidate) if candidate is not None else INFINITEBENCH_DEFAULT_OUTPUT_LEN


def sample_infinitebench_requests(
    dataset_path: str,
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    fixed_output_len: Optional[int] = None,
    min_context: Optional[int] = 100000,
    max_context: Optional[int] = 110000,
    sort_len: bool = False,
) -> List[DatasetRow]:
    """Load InfiniteBench-style requests.

    Two input shapes are accepted:
    - Raw InfiniteBench task file(s) (jsonl rows with `context`/`input`): the
      prompt is `context + "\\n" + input` and rows are kept when
      min_context <= prompt_len (+ output) <= max_context. Prompt lengths are
      tokenized here, so this path is expensive for 100K-token contexts.
    - A prebuilt band file (jsonl rows with `prompt`, optionally a cached
      `prompt_len`): tokenization is skipped when `prompt_len` is present.
      Band filtering is still applied to `prompt_len` so a mis-built file
      cannot silently widen the band.
    """
    files = _resolve_task_files(dataset_path)

    rows: List[Dict[str, Any]] = []
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    random.shuffle(rows)

    filtered_dataset: List[DatasetRow] = []
    per_task_counts: Dict[str, int] = {}
    for row in rows:
        if len(filtered_dataset) == num_requests:
            break

        if _is_prebuilt_row(row):
            prompt = row["prompt"]
            prompt_len = row.get("prompt_len")
            prompt_len = int(prompt_len) if prompt_len is not None else None
        else:
            if "context" not in row or "input" not in row:
                continue
            prompt = row["context"] + "\n" + row["input"]
            prompt_len = None

        output_len = _row_output_len(row, fixed_output_len)
        if output_len < 2:
            continue

        if prompt_len is None:
            prompt_len = len(tokenizer.encode(prompt))

        if min_context and prompt_len + output_len < min_context:
            continue
        if max_context and prompt_len + output_len > max_context:
            continue

        task = row.get("task", "unknown")
        per_task_counts[task] = per_task_counts.get(task, 0) + 1
        filtered_dataset.append(
            DatasetRow(prompt=prompt, prompt_len=prompt_len, output_len=output_len)
        )

    if sort_len:
        filtered_dataset.sort(key=lambda x: x.prompt_len)

    print(f"#InfiniteBench tasks: {per_task_counts}")
    print(f"#Input tokens: {np.sum([x.prompt_len for x in filtered_dataset])}")
    print(f"#Output tokens: {np.sum([x.output_len for x in filtered_dataset])}")
    return filtered_dataset
