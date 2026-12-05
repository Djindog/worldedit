"""Fit the CPU-only museum viewer classifier offline. Only classifier weights ship to inference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from scripts.collect_gallery_data import ArtPool, exhibit_arts, reachable_positions
from src.gallery_interactions import EXIT, NO_TARGET, WEIGHTS, features
from src.gallery_sim import FRAMES, FRAME_W, PAD_X, PAD_Y, T, RUG_X0, GallerySimulator
from src.tuxemon_sim import SimState


def label(x, y):
    if y >= 19*T + PAD_Y - 4 and RUG_X0*T + PAD_X - 4 <= x <= (RUG_X0 + 3)*T + PAD_X + 4:
        return EXIT
    for i, (left, top) in enumerate(FRAMES):
        if left - 4 <= x+8 <= left + FRAME_W+4 and top+56 <= y <= top+80:
            return i
    return NO_TARGET


def main():
    torch.manual_seed(12)
    torch.set_num_threads(4)
    rng = np.random.default_rng(12)
    sim = GallerySimulator()
    ground = sim.with_art(exhibit_arts(ArtPool(sim)))
    images, labels = [], []
    for x, y in reachable_positions(sim):
        st = SimState(x, y, int(rng.integers(4)), 0, False, False)
        images.append(features(sim.render_native(st, ground_override=ground)))
        labels.append(label(x, y))
    data, target = torch.tensor(np.stack(images)), torch.tensor(labels)
    groups = [np.flatnonzero(np.array(labels) == i) for i in range(NO_TARGET+1)]
    model = nn.Sequential(nn.Linear(data.shape[1], 160), nn.ReLU(), nn.Linear(160, 96), nn.ReLU(), nn.Linear(96, NO_TARGET+1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for step in range(1750):
        ids = np.concatenate([rng.choice(g, 12 if i != NO_TARGET else 64) for i, g in enumerate(groups)])
        batch = data[ids].reshape(-1, 24, 32, 3)
        gain = torch.rand(len(ids), 1, 1, 3)*.24 + .88
        batch = (batch * gain + torch.randn(len(ids), 1, 1, 3)*.05 + torch.randn_like(batch)*.045).flatten(1)
        loss = nn.functional.cross_entropy(model(batch), target[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    weights = {}
    for i, layer in enumerate(model[::2]):
        weights[f"w{i}"] = layer.weight.detach().numpy()
        weights[f"b{i}"] = layer.bias.detach().numpy()
    np.savez_compressed(WEIGHTS, **weights)


if __name__ == "__main__":
    main()
