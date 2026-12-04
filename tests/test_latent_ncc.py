import torch

from src.latent_ncc import estimate_deltas_from_latents, two_pass_step
from src.spatial_memory import SpatialMemoryBank


def test_verify_restores_clamped_pose_before_writing():
    """A false probe at the canvas edge must not offset the final memory write."""
    previous = torch.randn(1, 4, 16, 24, generator=torch.Generator().manual_seed(42))
    bank = SpatialMemoryBank(16, 24, canvas_h=32, canvas_w=40, device="cpu")
    bank.cam_x = 16
    bank.player_vx, bank.player_vy = 5, 3
    bank.write_observation(previous)
    calls = []

    def sample(mem, mask, steps):
        calls.append(steps)
        if steps == 1:
            assert not mask.any()
            return previous.roll(-1, dims=-1)
        assert mask.any()
        return previous

    frame, delta = two_pass_step(bank, previous, 4, sample)
    assert calls == [1, 3]
    assert delta == (0, 0, 0, 0)
    assert (bank.cam_x, bank.player_vx) == (16, 5)
    assert frame is previous


def test_idle_and_non_walking_actions_ignore_latent_changes():
    for action in (0, -1, 5, 6):
        assert estimate_deltas_from_latents(None, None, action, 22, 10) == (0, 0, 0, 0)
