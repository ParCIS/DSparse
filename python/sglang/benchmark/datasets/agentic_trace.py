import hashlib
import json
import os
from argparse import Namespace
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from transformers import PreTrainedTokenizerBase

from sglang.benchmark.datasets.common import BaseDataset, DatasetRow

# Keep the SGLang upstream default for OpenHands-style agentic traces.
DEFAULT_AGENTIC_OUTPUT_LEN = 220


@dataclass
class AgenticTraceDataset(BaseDataset):
    """Load the official SGLang multi-turn agentic trace format.

    The JSON root contains ``conversations``. Each conversation is a list of
    turns, and each turn contains only the new non-assistant ``messages`` for
    that round. ``bench_serving`` adds the server's generated assistant reply
    to the history before sending the next round.

    ``routed_dp_size`` is a local, opt-in fairness extension. It assigns every
    turn in one conversation to the same SGLang DP worker. With the option
    unset, behavior is identical to the upstream loader.
    """

    dataset_path: str
    num_requests: int
    fixed_output_len: Optional[int]
    offset: int
    max_turns: Optional[int]
    routed_dp_size: Optional[int]

    @classmethod
    def from_args(cls, args: Namespace) -> "AgenticTraceDataset":
        return cls(
            dataset_path=args.dataset_path,
            num_requests=args.num_prompts,
            fixed_output_len=args.sharegpt_output_len,
            offset=args.dataset_offset,
            max_turns=args.agentic_max_turns,
            routed_dp_size=args.agentic_routed_dp_size,
        )

    def load(
        self, tokenizer: PreTrainedTokenizerBase, model_id=None
    ) -> List[DatasetRow]:
        if not os.path.isfile(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")
        if self.routed_dp_size is not None and self.routed_dp_size < 1:
            raise ValueError("agentic-routed-dp-size must be positive")

        with open(self.dataset_path, encoding="utf-8") as trace_file:
            data = json.load(trace_file)

        conversations = data.get("conversations", [])
        if not conversations:
            raise ValueError(f"No 'conversations' found in {self.dataset_path}.")

        indexed_conversations = list(enumerate(conversations))
        offset = self.offset % len(indexed_conversations)
        if offset:
            indexed_conversations = (
                indexed_conversations[offset:] + indexed_conversations[:offset]
            )

        output_len = self.fixed_output_len or DEFAULT_AGENTIC_OUTPUT_LEN
        filtered_dataset: List[DatasetRow] = []
        for source_index, conversation in indexed_conversations:
            if self.num_requests > 0 and len(filtered_dataset) >= self.num_requests:
                break

            prompt = [turn["messages"] for turn in conversation if turn.get("messages")]
            if self.max_turns:
                prompt = prompt[: self.max_turns]
            if not prompt:
                continue

            # Informational only: multi-turn replay constructs each prompt online.
            prompt_len = int(conversation[0].get("prompt_tokens", 0))
            extra_request_body = {}
            if self.routed_dp_size is not None:
                session_id = str(
                    conversation[0].get("session_id", f"conversation-{source_index}")
                )
                digest = hashlib.sha256(session_id.encode("utf-8")).digest()
                extra_request_body["routed_dp_rank"] = (
                    int.from_bytes(digest[:8], "big") % self.routed_dp_size
                )

            filtered_dataset.append(
                DatasetRow(
                    prompt=prompt,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    extra_request_body=extra_request_body,
                )
            )

        if not filtered_dataset:
            raise ValueError(
                f"No usable conversations loaded from {self.dataset_path}."
            )

        num_turns = [len(row.prompt) for row in filtered_dataset]
        print(
            f"#Conversations: {len(filtered_dataset)} "
            f"(offset={offset}, turns/conv min={min(num_turns)} "
            f"max={max(num_turns)} avg={np.mean(num_turns):.1f})"
        )
        print(f"#Output tokens per turn: {output_len}")
        return filtered_dataset
