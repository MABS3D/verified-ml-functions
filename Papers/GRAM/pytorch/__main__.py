"""Run a small reproducible smoke example with no external assets."""

import torch

from .model import GRAM, GRAMConfig, train_batch


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    inputs = torch.tensor([[1, 2, 1, 3], [3, 1, 1, 2]])
    targets = torch.tensor([[2, 3, 2, 1], [1, 2, 2, 3]])
    model = GRAM(GRAMConfig(4, 4, dim=16, ffn_dim=24, attention_heads=2,
                            blocks=1, register_tokens=2, refinements=2, transitions=2,
                            supervision=2, noise_dim=8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1.0)
    losses = train_batch(model, optimizer, inputs, targets, act=None)
    with torch.no_grad():
        elbo = model.full_elbo(inputs, targets, samples=4)
        prediction = model.predict(inputs, width=5)
    print("Segment losses", losses.tolist())
    print("Monte Carlo ELBO", elbo.tolist())
    print("Predictions", prediction.selected.tolist())


if __name__ == "__main__":
    main()
