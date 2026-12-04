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


def test_ambiguous_probe_uses_memory_free_second_pass_and_skips_write():
    # A spatially constant background gives the two camera hypotheses equal scores.
    prev = torch.ones(1, 4, 16, 24)
    bank = SpatialMemoryBank(16, 24, canvas_h=32, canvas_w=40, device="cpu")
    bank.player_vx, bank.player_vy = 5, 3
    bank.write_observation(prev)
    seen = []

    def sample(mem, mask, steps):
        seen.append(steps)
        assert not mask.any() and not mem.any()
        return prev + 1

    trace = {}
    before = bank.canvas.clone()
    _, delta = two_pass_step(bank, prev, 4, sample, probe_steps=3, protect=True,
                             clean_write=True, trace=trace)
    assert seen == [3, 3]
    assert delta == (0, 0, 0, 0)
    assert trace["ambiguous"] and not trace["memory_write"]
    assert torch.equal(before, bank.canvas)


def test_memory_off_probe_is_the_autoregressive_output():
    prev = torch.randn(1, 4, 16, 24, generator=torch.Generator().manual_seed(42))
    bank = SpatialMemoryBank(16, 24, canvas_h=32, canvas_w=40, device="cpu")
    moved = prev.roll(-1, dims=-1)
    seen = []

    def sample(mem, mask, steps):
        seen.append(steps)
        assert not mask.any()
        return moved

    trace = {}
    frame, delta = two_pass_step(bank, prev, 4, sample, probe_steps=2,
                                 probe_only=True, trace=trace)
    assert seen == [2] and frame is moved
    assert delta == (1, 0, 1, 0)
    assert not bank.valid.any()
    assert set(trace["probe"]) == {"camera_gain", "player_gain", "delta"}


def test_clean_write_requires_pass_two_displacement_agreement():
    prev = torch.randn(1, 4, 16, 24, generator=torch.Generator().manual_seed(42))
    bank = SpatialMemoryBank(16, 24, canvas_h=32, canvas_w=40, device="cpu")
    bank.player_vx, bank.player_vy = 5, 3
    bank.write_observation(prev)
    before = bank.canvas.clone()
    trace = {}

    def sample(mem, mask, steps):
        if steps == 2:
            assert not mask.any()
            return prev.roll(-1, dims=-1)
        assert mask.any()
        return prev

    _, delta = two_pass_step(bank, prev, 4, sample, probe_steps=2, protect=True,
                             clean_write=True, trace=trace)
    assert trace["probe"]["delta"][:2] == (1, 0)
    assert delta[:2] == (0, 0)
    assert trace["memory_read"] and not trace["memory_write"]
    assert torch.equal(bank.canvas, before)
