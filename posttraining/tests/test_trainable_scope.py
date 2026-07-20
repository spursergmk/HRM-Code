import unittest

try:
    import torch
except ModuleNotFoundError as error:  # Local documentation-only environments may omit PyTorch.
    raise unittest.SkipTest("PyTorch is unavailable") from error
from torch import nn

from models.trainable_scope import apply_trainable_scope


class ToyHRM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.H_level = nn.Linear(4, 4)
        self.model.L_level = nn.Linear(4, 4)
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)


class TrainableScopeTests(unittest.TestCase):
    def test_low_selects_only_low_level(self):
        model = ToyHRM()
        report = apply_trainable_scope(model, "low")
        selected = {name for name, param in model.named_parameters() if param.requires_grad}
        self.assertTrue(selected)
        self.assertTrue(all(name.startswith("model.L_level.") for name in selected))
        self.assertEqual(report.trainable_tensors, len(selected))

    def test_high_selects_only_high_level(self):
        model = ToyHRM()
        apply_trainable_scope(model, "high")
        selected = {name for name, param in model.named_parameters() if param.requires_grad}
        self.assertTrue(all(name.startswith("model.H_level.") for name in selected))

    def test_all_restores_every_parameter(self):
        model = ToyHRM()
        apply_trainable_scope(model, "low")
        report = apply_trainable_scope(model, "all")
        self.assertTrue(all(param.requires_grad for param in model.parameters()))
        self.assertEqual(report.total_parameters, report.trainable_parameters)

    def test_frozen_parameters_do_not_change(self):
        model = ToyHRM()
        apply_trainable_scope(model, "low")
        frozen_before = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if not param.requires_grad
        }
        optimizer = torch.optim.SGD(
            [param for param in model.parameters() if param.requires_grad], lr=0.1
        )
        model.model.L_level(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        for name, before in frozen_before.items():
            self.assertTrue(torch.equal(before, dict(model.named_parameters())[name]))


if __name__ == "__main__":
    unittest.main()
