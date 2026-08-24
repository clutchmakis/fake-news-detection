import copy

import torch
from torch import nn

from fake_news_detection.pruning import detect_superweights, prune_to_sparsity, sparsity_report


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(4, 3)
        self.linear = nn.Linear(3, 2)
        self.norm = nn.LayerNorm(2)
        with torch.no_grad():
            value = 1.0
            for parameter in self.parameters():
                parameter.copy_(
                    torch.arange(value, value + parameter.numel()).reshape_as(parameter)
                )
                value += parameter.numel()

    def forward(self, tokens):
        return self.norm(self.linear(self.embedding(tokens)))


def test_whole_model_incremental_pruning_and_protection():
    model = TinyModel()
    bias = model.linear.bias.detach().clone()
    layer_norm = copy.deepcopy(model.norm.state_dict())
    protected, records = detect_superweights(
        model, {"linear": torch.tensor([100.0, 1.0, 1.0])}, per_layer=1
    )
    protected_index = next(iter(protected["linear.weight"]))
    protected_value = model.linear.weight.flatten()[protected_index].item()
    assert records[0]["column"] == 0

    first = prune_to_sparsity(model, 0.25, protected=protected)
    first_masks = {
        name: parameter.detach().eq(0).clone()
        for name, parameter in model.named_parameters()
        if parameter.ndim > 1
    }
    second = prune_to_sparsity(model, 0.5, protected=protected)

    assert first["achieved_prunable_sparsity"] == 4 / 18
    assert second["achieved_prunable_sparsity"] == 0.5
    assert all(
        torch.all(mask <= dict(model.named_parameters())[name].detach().eq(0))
        for name, mask in first_masks.items()
    )
    assert protected_value in model.linear.weight.flatten().tolist()
    assert torch.equal(model.linear.bias, bias)
    assert all(
        torch.equal(model.norm.state_dict()[name], value) for name, value in layer_norm.items()
    )
    assert sparsity_report(model, 0.5)["prunable_parameters"] == 18
