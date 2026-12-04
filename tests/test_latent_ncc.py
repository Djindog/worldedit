import pytest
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


@pytest.mark.parametrize("action,dx,dy", [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)])
def test_camera_shift(action, dx, dy):
    prev = torch.randn(4, 16, 24, generator=torch.Generator().manual_seed(7))
    cur = prev.roll((-dy, -dx), dims=(-2, -1))
    assert estimate_deltas_from_latents(cur, prev, action, 8, 3) == (dx, dy, dx, dy)


def test_in_place_facing_change_with_high_reveal_energy():
    prev = torch.randn(4, 16, 24, generator=torch.Generator().manual_seed(8))
    # Alternating columns anticorrelate after a one-cell horizontal shift.
    sprite = torch.tensor([-1., 1., -1., 1.]).expand(4, 8, 4)
    prev[:, 3:11, 8:12] = sprite
    cur = prev.clone()
    cur[:, 3:11, 8:12] += 2
    cur[:, 3:11, 12] = 1  # continue the turned sprite's pattern at the sample edge
    shifted = cur[:, 5:11, 9:13]
    assert torch.corrcoef(torch.stack([sprite[:, 2:].reshape(-1), shifted.reshape(-1)]))[0, 1] < 0
    delta, stats = estimate_deltas_from_latents(cur, prev, 4, 8, 3, debug=True)
    assert stats["player_gain"] < -0.1
    assert delta == (0, 0, 0, 0)


@pytest.mark.parametrize("action,dx,dy,x,y,height", [
    (4, 1, 0, 8, 3, 8), (1, 0, -1, 8, 0, 3), (3, -1, 0, 0, 3, 8),
    (4, 1, 0, 20, 3, 8), (2, 0, 1, 8, 8, 8),
])
def test_border_move_on_valid_core_overlap(action, dx, dy, x, y, height):
    rng = torch.Generator().manual_seed(9)
    background = torch.randn(4, 16, 24, generator=rng)
    prev, cur = background.clone(), background.clone()
    sprite = torch.randn(4, height - 2, 4, generator=rng)
    prev[:, y+2:y+height, x:x+4] = sprite
    # Paint each destination cell independently, clipping at the viewport.
    for row in range(height - 2):
        for col in range(4):
            yy, xx = y + 2 + row + dy, x + col + dx
            if 0 <= yy < 16 and 0 <= xx < 24:
                cur[:, yy, xx] = sprite[:, row, col]
    assert estimate_deltas_from_latents(cur, prev, action, x, y, height) == (0, 0, dx, dy)


@pytest.mark.parametrize("height", [1, 2])
def test_empty_core_at_viewport_origin(height):
    prev = torch.randn(4, 16, 24, generator=torch.Generator().manual_seed(10))
    cur = prev.clone()
    cur[:, :height, :4] += 5
    delta, stats = estimate_deltas_from_latents(cur, prev, 1, 0, 0, height, debug=True)
    assert delta == (0, 0, 0, 0)
    assert stats["player_gain"] == 0.0
