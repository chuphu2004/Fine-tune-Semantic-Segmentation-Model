"""Self-checks for scripts/fix_bonus_night.py (no GPU, no data). Run: python tests/test_fix_bonus.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fix_bonus_night import fill_gaps, fix_glare, fix_rail  # noqa: E402

H, W = 720, 1280
NOKEEP = np.zeros((H, W), bool)


def scene():
    """Sky (10) on top, building (2) below, p = B2 says building everywhere, dark image."""
    m = np.full((H, W), 2, np.uint8)
    m[:300] = 10
    return m, np.full((H, W), 2, np.uint8), np.zeros((H, W), np.uint8)


def test_gap_thin_band_filled():
    m, p, g = scene()
    m[295:305] = 255  # 10 px band between sky and building
    out = fill_gaps(m, p, g, NOKEEP)
    assert not (out == 255).any() and set(np.unique(out[295:305])) == {2, 10}


def test_gap_big_bottom_block_kept_small_isolated_filled():
    m, p, g = scene()
    m[H - 200:, 500:800] = 255  # touches the bottom
    m[400:460, 100:160] = 255  # 60x60, isolated
    m[350:550, 900:1200] = 255  # 200x300 mid image: too big to be "small", not thin -> kept
    out = fill_gaps(m, p, g, NOKEEP)
    assert (out[H - 170:, 530:770] == 255).all() and (out[380:520, 930:1170] == 255).all()  # corners are thin by design
    assert (out[400:460, 100:160] == 2).all()


def test_gap_keep_and_bright_vegetation():
    m, p, g = scene()
    m[295:305] = 255
    keep = NOKEEP.copy()
    keep[295:305, :100] = True
    out = fill_gaps(m, p, g, keep)
    assert (out[295:305, :100] == 255).all() and not (out[295:305, 100:] == 255).any()
    m = np.full((H, W), 8, np.uint8)
    m[:, 600:610] = 255
    g = np.full((H, W), 100, np.uint8)
    p = m.copy()
    p[p == 255] = 8
    assert (fill_gaps(m, p, g, NOKEEP)[:, 600:610] == 255).all()  # bright -> would recreate the glare error
    assert (fill_gaps(m, p, np.zeros_like(g), NOKEEP)[:, 600:610] == 8).all()  # dark -> filled


def test_glare():
    m = np.full((40, 40), 8, np.uint8)
    g = np.full((40, 40), 100, np.uint8)
    for b2, want in ((10, 10), (8, 8), (13, 255)):
        assert (fix_glare(m, np.full((40, 40), b2, np.uint8), g) == want).all(), b2
    p = np.full((40, 40), 10, np.uint8)
    g[:, 20:] = 0  # dark vegetation next to the glare: only the 15 px dilation reaches
    out = fix_glare(m, p, g)
    assert (out[:, :20] == 10).all() and (out[:, 20:27] == 10).all() and (out[:, 30:] == 8).all()


def test_rail():
    m = np.zeros((H, W), np.uint8)
    rail = np.zeros((H, W), bool)
    rail[300:500, 400:600] = True
    rail[340:360, 450:550:20] = False  # small holes (sleeper stripes)
    m[320:340, 450:470] = 13  # car inside the rail
    out = fix_rail(m, rail)
    assert (out[300:500, 400:600][m[300:500, 400:600] == 0] == 255).all()  # road, holes included
    assert (out[320:340, 450:470] == 13).all() and (out[:300] == 0).all()
    small = np.zeros((H, W), bool)
    small[:50, :50] = True  # 2500 px
    assert (fix_rail(m, small) == m).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
