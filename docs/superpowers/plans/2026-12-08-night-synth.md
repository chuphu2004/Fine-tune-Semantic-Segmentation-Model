# Night Synth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 500 ảnh đêm 1280×720 có mask trainId, làm từ ảnh BDD train ban ngày. Thiết kế: `docs/superpowers/specs/2026-12-08-night-synth-design.md`.

**Architecture:**
- Code nằm trong một script `scripts/synth_night.py`, chia các bước `split`, `select`, `bank`, `paste`, `night`, `qc`, `sheet`, `export`.
- Mỗi bước đọc và ghi trong `synth_night/`. Bước nào đã có kết quả thì bỏ qua, nên chạy lại được sau khi bị ngắt.
- Các hàm thuần numpy (`split_ids`, `foot_scale`, `paste`) có test trong `tests/test_core.py`.

**Tech Stack:**
- numpy, Pillow, opencv-python-headless (Canny, connected components).
- diffusers 0.43 `StableDiffusionXLControlNetImg2ImgPipeline`.
- B2 qua `src.evaluate.load_run` và `predict`.

## Global Constraints

- Ảnh nguồn chỉ lấy từ `splits/train.txt`, nửa có `int(sha1(id).hexdigest(), 16) % 2 == 0`. Không bao giờ dùng minival hoặc test.
- Mask là uint8 trainId 0–18, 255 = ignore, kích thước 720×1280. Mọi lần resize mask đều dùng **nearest**.
- Model:
  - `stabilityai/stable-diffusion-xl-base-1.0` @ `462165984030d82259a11f4367a4eed129e94a7b`, fp16.
  - `diffusers/controlnet-canny-sdxl-1.0-mid` @ `4d3e948836782759082d16985b139cfcae06109d`, fp16.
  - Cả hai nằm trong `HF_HOME=F:\AI20k\_models\huggingface` và chạy offline.
- Đầu ra `synth_night/` nằm trong `.gitignore`. Commit với tên `chuphu2004`, không có dòng AI attribution.

---

### Task 1: Hàm thuần + test

**Files:** Create `scripts/synth_night.py`. Modify `tests/test_core.py` (thêm `test_synth_night`) và `.gitignore` (thêm `synth_night/`).

**Interfaces (Produces):**
- `split_ids(ids: list[str]) -> tuple[list[str], list[str]]`: trả về (phu, partner), giữ thứ tự gốc.
- `foot_scale(y_new, y_orig, horizon) -> float`: tính `(y_new - horizon) / (y_orig - horizon)`.
- `paste(img HxWx3 uint8, mask HxW uint8, rgb hxwx3, cls hxw uint8, sel hxw bool, top, left) -> (img, mask)`: trả về bản sao, ghi đè đúng các pixel `sel`.

- [ ] Viết test:

```python
def test_synth_night():
    from scripts.synth_night import foot_scale, paste, split_ids
    ids = [f"id{i}" for i in range(50)]
    a, b = split_ids(ids)
    assert not set(a) & set(b) and sorted(a + b) == sorted(ids) and split_ids(ids) == (a, b) and a and b
    assert foot_scale(524, 424, 324) == 2.0
    img, mask = np.zeros((10, 12, 3), np.uint8), np.full((10, 12), 2, np.uint8)
    rgb = np.full((3, 2, 3), 7, np.uint8)
    cls = np.array([[12, 12], [17, 17], [17, 0]], np.uint8)
    sel = np.array([[1, 1], [1, 1], [1, 0]], bool)
    i2, m2 = paste(img, mask, rgb, cls, sel, top=4, left=5)
    assert (m2[4:7, 5:7][sel] == cls[sel]).all() and m2[6, 6] == 2  # unselected pixel of the crop untouched
    assert (m2 != mask).sum() == 5 and (i2 != img).any(2).sum() == 5 and (mask == 2).all()  # input not mutated
```

- [ ] Chạy `PYTHONIOENCODING=utf-8 python -m tests.test_core`. Lần này phải FAIL vì chưa có module.
- [ ] Viết các hàm. Chạy lại, phải in `ok test_synth_night` và cả 10 test đều `ok`.
- [ ] Commit `feat: synth_night pure helpers + test`.

### Task 2: `split`, `select`, `bank`, `paste` (CPU)

**Files:** Modify `scripts/synth_night.py`.

**Interfaces (Produces):**
- `synth_night/sources_{phu,partner}.txt`
- `synth_night/phu/base.txt`: toàn bộ danh sách đã xếp hạng.
- `phu/bank/<src>_<k>.npz` (`rgb`, `cls`, `sel`) và `phu/bank.jsonl`.
- `phu/day/<id>.jpg`, `phu/mask/<id>.png`, `phu/paste.jsonl` (`id`, `pastes[{bank_id, src, x, y, scale, flip}]`).

- [ ] Chạy:

```
python scripts/synth_night.py split
python scripts/synth_night.py select
python scripts/synth_night.py bank
python scripts/synth_night.py paste --n 550
```

  Kỳ vọng:
  - Hai nửa có khoảng 3250 ảnh mỗi nửa.
  - `base.txt` có ≥ 550 dòng.
  - Kho có ≥ 150 cụm.
  - Có 550 cặp day/mask.
- [ ] Ghép sheet cho 8 ảnh dán đầu tiên (`sheet --stage day`), xem bằng mắt.
- [ ] Commit.

### Task 3: `night` + chạy thử 10 ảnh

**Files:** Modify `scripts/synth_night.py`.

- [ ] Chạy `python scripts/synth_night.py night --n 10`, rồi `sheet --stage night --n 10`.
- [ ] Gửi sheet cho Phu duyệt. Chỉnh `--strength`, `--cond`, prompt cho tới khi Phu đồng ý.
- [ ] Commit tham số đã chốt làm mặc định.

### Task 4: Cả lô + `qc` + `export`

- [ ] Chạy `night --n 550` (chạy nền, khoảng 2–3 giờ, resume được).
- [ ] Chạy `qc`, rồi `export --keep 500`.

  Kỳ vọng:
  - 500 cặp ảnh/mask, kích thước 720×1280.
  - Không id nguồn nào nằm trong `minival.txt` hoặc `test.txt`.
- [ ] Ghép sheet cho toàn bộ ảnh đã export, đưa Phu soát. Ảnh bị loại ghi vào `phu/reject.txt`, rồi chạy lại `export`.
- [ ] Commit code. Dữ liệu không commit.
