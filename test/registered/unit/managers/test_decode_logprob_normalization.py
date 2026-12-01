import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)


class TestDecodeLogprobNormalization(unittest.TestCase):
    def normalize(self, logits, ids):
        batch = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            is_spec_v2=False,
            return_logprob=True,
        )
        return SchedulerBatchResultProcessor._normalize_decode_outputs(
            None, batch=batch, result=None, logits_output=logits, next_token_ids=ids
        )

    def test_logprob_without_requested_token_ids(self):
        # Ordinary return_logprob=True produces a per-request empty list when
        # token_ids_logprob was not requested. It is not an empty Tensor.
        logits = SimpleNamespace(
            next_token_logprobs=torch.tensor([-0.5]),
            next_token_top_logprobs_val=None,
            next_token_top_logprobs_idx=None,
            next_token_token_ids_logprobs_val=[[]],
        )
        self.assertEqual(self.normalize(logits, torch.tensor([42])), ([42], [-0.5]))
        self.assertEqual(logits.next_token_token_ids_logprobs_val, [[]])

    def test_mixed_optional_logprobs_preserve_request_alignment(self):
        logits = SimpleNamespace(
            next_token_logprobs=torch.tensor([-0.5, -1.0]),
            next_token_top_logprobs_val=[[], torch.tensor([-1.0, -2.0])],
            next_token_top_logprobs_idx=[[], torch.tensor([7, 8])],
            next_token_token_ids_logprobs_val=[[], torch.tensor([-3.0])],
        )
        self.assertEqual(self.normalize(logits, [42, 7]), ([42, 7], [-0.5, -1.0]))
        self.assertEqual(logits.next_token_top_logprobs_val, [[], [-1.0, -2.0]])
        self.assertEqual(logits.next_token_top_logprobs_idx, [[], [7, 8]])
        self.assertEqual(logits.next_token_token_ids_logprobs_val, [[], [-3.0]])


if __name__ == '__main__':
    unittest.main()
