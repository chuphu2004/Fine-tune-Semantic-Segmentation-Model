"""Self-checks for scripts/qc_bonus_night.py (no GPU, no data). Run: python tests/test_qc_bonus.py"""
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.qc_bonus_night import dhash, dist, judge, parse, to_arr  # noqa: E402


def test_dhash():
    ramp = Image.fromarray(np.tile(np.arange(0, 256, 2, dtype=np.uint8), (100, 1)))  # brightens left to right
    h = dhash(ramp)
    assert len(h) == 16 and h == "ff" * 8  # every pixel is darker than its right neighbour
    assert h == dhash(ramp.resize((640, 360)))
    inv = dhash(ramp.transpose(Image.FLIP_LEFT_RIGHT))
    assert inv == "00" * 8 and dist(h, to_arr([inv, h, "0000000000000001"])).tolist() == [64, 0, 63]


def score_row(name, sha, dhash_hex, gray=30.0, errors=(), ignore=0.1, diag=(100000, 100000)):
    r = {"image": name, "source": "add_B02", "sha256": sha, "errors": list(errors)}
    if not errors:
        conf = np.zeros((19, 19), np.int64)
        conf[0, 0], conf[1, 1] = diag
        r.update(gray=gray, dhash=dhash_hex, ignore=ignore, conf=conf.tolist())
    return r


def test_judge():
    a = parse(["verdict"])
    rnd = lambda name: np.random.default_rng(zlib.crc32(name.encode())).normal(size=576)  # noqa: E731
    same = {("own", "f_leak.jpg"): rnd("city_0002"), ("bdd", "city_0002"): rnd("city_0002"),
            ("own", "k_a.jpg"): rnd("k_a.jpg"),
            ("own", "k_b.jpg"): rnd("k_a.jpg") + 0.1 * rnd("noise")}
    # every other thumbnail is unrelated noise: a close dHash alone must not give leak / near_dup
    thumb = lambda kind, name: same.get((kind, name), rnd(kind + name))  # noqa: E731
    far = {"city_0001": "ffffffffffffffff", "city_0002": "0f0f0f0f0f0f0f0f"}  # BDD minival / test hashes
    rows = [
        score_row("a_clean.jpg", "s1", "00ff00ff00ff00ff"),
        score_row("b_badmask.jpg", "s2", None, errors=["bad_mask:mode_P"]),
        score_row("c_dusk.jpg", "s3", "aaaaaaaa00000000", gray=75),
        score_row("d_orig.jpg", "s4", "5555555555555555"),
        score_row("e_copy.jpg", "s4", "5555555555555555"),
        score_row("f_leak.jpg", "s5", "0f0f0f0f0f0f0f0e"),
        score_row("g_day_wrong.jpg", "s6", "0123456789abcdef", gray=90, ignore=0.95, diag=(10, 10)),
        score_row("h_missing_person.jpg", "s7", "f0f00f0ff0f00f0f"),
        score_row("i_ignore_high.jpg", "s8", "3333333333333333", ignore=0.85),
        score_row("j_hash_only.jpg", "s9", "0f0f0f0f0f0f0f1f"),  # 2 bits from city_0002 and f_leak, uncorrelated
        score_row("l_wrong.jpg", "s12", "1111111111111111"),
        score_row("m_mismatch.jpg", "s13", "2222222222222222", diag=(10, 10)),
        score_row("n_night_city.jpg", "s14", "4444444444444444", gray=85),  # lit street, dark sky
        score_row("o_day.jpg", "s15", "5a5a5a5a5a5a5a5a", gray=85),
        score_row("p_dusk_sky.jpg", "s16", "6666666666666666", gray=74),
        score_row("k_a.jpg", "s10", "7e7e7e7e7e7e7e7e"),
        score_row("k_b.jpg", "s11", "7e7e7e7e7e7e7e7f"),
    ]
    rows[7]["conf"][0][11] = 6000
    rows[7]["conf"][0][12] = 6000  # B2 sees a person in 6000 px where the mask has none; rider is not auto-checked: no miss:rider
    by = {r["image"]: r for r in rows}
    by["l_wrong.jpg"]["conf"][11][11], by["l_wrong.jpg"]["conf"][11][0] = 100, 6000  # person mask that B2 calls road
    by["m_mismatch.jpg"]["conf"][0][1] = 5000
    sky = {"g_day_wrong.jpg": 150, "p_dusk_sky.jpg": 130, "n_night_city.jpg": 40, "o_day.jpg": 150}.get  # sky gray; default 40
    res = {r["image"]: r for r in judge(rows, far, a, thumb, lambda n: sky(n, 40))}
    assert res["a_clean.jpg"]["verdict"] == "pass" and res["a_clean.jpg"]["reasons"] == []
    assert res["b_badmask.jpg"]["verdict"] == "reject" and res["b_badmask.jpg"]["reasons"] == ["bad_mask:mode_P"]
    assert res["b_badmask.jpg"]["gray"] is None and res["b_badmask.jpg"]["miou"] is None
    assert res["c_dusk.jpg"]["verdict"] == "review" and res["c_dusk.jpg"]["reasons"] == ["bright:75.0:40.0"]
    assert res["d_orig.jpg"]["verdict"] == "pass"  # an exact copy is a dup, not a near_dup
    assert res["e_copy.jpg"]["verdict"] == "reject" and res["e_copy.jpg"]["reasons"] == ["dup:d_orig.jpg"]
    assert res["f_leak.jpg"]["reasons"] == ["leak:city_0002:1.000"]
    assert res["g_day_wrong.jpg"]["verdict"] == "reject"
    assert {"not_night:90.0:150.0", "empty_mask:0.950"} <= set(res["g_day_wrong.jpg"]["reasons"])
    assert not any(x.startswith("ignore_high") for x in res["g_day_wrong.jpg"]["reasons"])
    assert res["i_ignore_high.jpg"]["reasons"] == ["ignore_high:0.850"] and res["i_ignore_high.jpg"]["verdict"] == "review"
    assert res["l_wrong.jpg"]["reasons"] == ["wrong:person"] and res["l_wrong.jpg"]["verdict"] == "review"
    assert res["m_mismatch.jpg"]["verdict"] == "reject" and res["m_mismatch.jpg"]["reasons"][0].startswith("mask_mismatch:0.0")
    assert res["n_night_city.jpg"]["reasons"] == ["bright:85.0:40.0"] and res["n_night_city.jpg"]["verdict"] == "review"
    assert res["o_day.jpg"]["reasons"] == ["not_night:85.0:150.0"] and res["o_day.jpg"]["verdict"] == "reject"
    assert res["p_dusk_sky.jpg"]["reasons"] == ["bright:74.0:130.0"]
    assert res["j_hash_only.jpg"]["verdict"] == "pass" and res["f_leak.jpg"]["reasons"] == ["leak:city_0002:1.000"]
    assert res["k_a.jpg"]["reasons"] == [f"near_dup:k_b.jpg:{res['k_a.jpg']['reasons'][0].split(':')[2]}"]
    assert res["k_b.jpg"]["verdict"] == "review" and res["k_b.jpg"]["reasons"][0].startswith("near_dup:k_a.jpg:")
    assert res["h_missing_person.jpg"]["reasons"] == ["miss:person"]


def test_low_agree_is_source_relative():
    a = parse(["verdict"])
    thumb = lambda kind, name: np.random.default_rng(zlib.crc32((kind + name).encode())).normal(size=576)  # noqa: E731

    def row(name, src, miou, k):
        r = score_row(name, name, f"{k:016x}", diag=(100, 100))
        r["source"] = src
        e = round((100 / miou - 100) / 2)  # classes 0 and 1 swap e px each: IoU = 100 / (100 + 2e)
        r["conf"][0][1] = r["conf"][1][0] = e
        return r

    rows = [row("a_00.jpg", "A", 0.2, 1), row("a_01.jpg", "A", 0.3, 2)] + [row(f"a_{i:02d}.jpg", "A", 0.9, i + 1) for i in range(2, 10)]
    rows += [row("b_00.jpg", "B", 0.2, 20), row("c_00.jpg", "C", 0.2, 30), row("c_01.jpg", "C", 0.9, 31)]
    res = {r["image"]: r for r in judge(rows, {"x": "ffffffffffffffff"}, a, thumb, lambda n: 40.0)}
    low = sorted(k for k, r in res.items() if any(x.startswith("low_agree") for x in r["reasons"]))
    # a_01 (0.3 < 0.36) is above the source p10; b_00 is alone in its source (its own p10); c_00 is the low outlier of C
    assert low == ["a_00.jpg", "c_00.jpg"], low
    assert "low_agree:0.200" in res["a_00.jpg"]["reasons"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
