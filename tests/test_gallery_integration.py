import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.gallery_world import GalleryWorld, load_manifest, ART_DIR
from src.gallery_interactions import NO_TARGET
from src.gallery_bounds import blocks
from pathlib import Path


def test_museum_starts_unassisted(monkeypatch):
    monkeypatch.delenv("WORLDEDIT_GALLERY_CLAMP", raising=False)
    gallery = GalleryWorld(SimpleNamespace(device="cpu"))
    assert not gallery.clamp
    assert not gallery.inside


def test_optional_assist_stops_a_westward_step_at_the_boundary():
    # NCC has already registered 66 westward cells from the entrance.
    mem = SimpleNamespace(cam_x=100-66, cam_y=100, player_vx=22, player_vy=10)
    assert blocks((122, 110), mem, 3)
    assert not blocks((122, 110), mem, 4)


def test_exhibition_plaques_are_english_and_media_exist():
    catalogue = load_manifest()
    slots = catalogue["works_slots"] + catalogue["journey_slots"]
    assert sorted(slots) == list(range(13))
    assert len(catalogue["works"]) == len(catalogue["works_slots"]) == 9
    for work in catalogue["works"]:
        for key in ("title", "description", "credit"):
            assert work[key] and not re.search("[가-힣]", work[key])
        assert (Path(ART_DIR) / work["media"]).is_file()


def test_central_frame_uses_its_own_plaque():
    gallery = GalleryWorld(SimpleNamespace(device="cpu"))
    gallery.start_cell = (122, 110)
    gallery.memory = SimpleNamespace(cam_x=100, cam_y=84, player_vx=22, player_vy=10)
    gallery.viewer_walls = load_manifest()["viewer_walls"]
    gallery.exhibits = [None]*13
    gallery.target = 8
    assert gallery.looking_at() == 10
    gallery.target = NO_TARGET
    assert gallery.looking_at() is None
