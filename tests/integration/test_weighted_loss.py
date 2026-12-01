import unittest

import torch

from src.training_helpers import evaluate, train_one_epoch


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([[2., -1.], [0., 1.], [-1., 2.], [1., 0.], [3., -2.]]))

    def forward(self, numeric, **kwargs):
        return self.logits[numeric]


class WeightedLossTests(unittest.TestCase):
    def test_train_and_evaluation_report_whole_dataset_cross_entropy(self):
        model = FixedLogits()
        labels = torch.tensor([0, 1, 0, 0, 1])
        indices = torch.arange(len(labels))
        # Freeze the logits across optimizer steps so both reports have the same reference.
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        for weights in (None, torch.tensor([0.2, 2.0])):
            criterion = torch.nn.CrossEntropyLoss(weight=weights)
            expected = criterion(model.logits, labels).item()
            for size in (1, 2, len(labels)):
                with self.subTest(weights=weights, batch_size=size):
                    batches = []
                    for group in indices.split(size):
                        batch = dict.fromkeys(("seq_pitch", "seq_zone", "numeric", "pitcher", "stand", "p_throws"), group)
                        batches.append({**batch, "label": labels[group]})
                    train = train_one_epoch(model, batches, criterion, optimizer, "cpu")
                    metrics = evaluate(model, batches, criterion, "cpu", {0: "FF", 1: "SL"})
                    self.assertAlmostEqual(train, expected, places=6)
                    self.assertAlmostEqual(metrics["loss"], expected, places=6)
