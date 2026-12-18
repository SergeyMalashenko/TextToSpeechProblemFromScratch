"""Weight updates must not be confused with BatchNorm buffer changes."""
import copy
import unittest
import torch
from scripts.compare_transformer_checkpoints import compare_weights, optimizer_progress


class CheckpointWeightAuditTests(unittest.TestCase):
    def test_buffers_do_not_count_as_weight_changes(self):
        first = {"model": {"embedding.weight": torch.ones(2, 2),
                           "postnet.convolutions.0.1.running_mean": torch.zeros(2),
                           "postnet.convolutions.0.1.num_batches_tracked": torch.tensor(0)}}
        second = copy.deepcopy(first)
        second["model"]["postnet.convolutions.0.1.running_mean"] += 1
        second["model"]["postnet.convolutions.0.1.num_batches_tracked"] += 1
        groups, buffers = compare_weights(first, second)
        self.assertEqual(groups["text_embedding"]["changed"], 0)
        self.assertEqual(len(buffers), 2)
        second["model"]["embedding.weight"][0, 0] += 0.01
        groups, _ = compare_weights(first, second)
        self.assertEqual(groups["text_embedding"]["changed"], 1)
        self.assertGreater(groups["text_embedding"]["max_delta"], 0)

    def test_prefixes_and_optimizer_progress(self):
        groups, _ = compare_weights({"module.encoder.weight": torch.ones(3)},
                                    {"encoder.weight": torch.ones(3)})
        self.assertEqual(groups["encoder"]["changed"], 0)
        checkpoint = {"optimizer": {"state": {0: {"step": torch.tensor(7.)}, 1: {"step": 9}}}}
        self.assertEqual(optimizer_progress(checkpoint), (7, 9))


if __name__ == "__main__":
    unittest.main()
