"""
test_control_camera.py
======================
Unit tests for algorithm/control_camera.py.
Uses synthetic (numpy-generated) RGB frames — no real camera needed.

Run with:
    ../.venv/bin/python3 test_control_camera.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2

# ── Module under test ─────────────────────────────────────────────────────────
from algorithm.control_camera import (
    Color,
    ColorDetectionStatus,
    DetectionStatus,
    color_to_detection_status,
    convert_to_hsv,
    create_color_masks,
    calculate_color_positions,
    calculate_color_ratios,
    determine_detection_status,
    create_overlay_visualization,
    extract_info,
)
from config_loader import get_config

# ── Helpers ───────────────────────────────────────────────────────────────────

W, H = 320, 240  # synthetic frame size

def blank_bgr():
    return np.zeros((H, W, 3), dtype=np.uint8)

def red_bgr_frame(left_pct=0.0, right_pct=1.0):
    frame = blank_bgr()
    frame[:, int(left_pct*W):int(right_pct*W)] = (0, 0, 255)  # BGR Red
    return frame

def green_bgr_frame(left_pct=0.0, right_pct=1.0):
    frame = blank_bgr()
    frame[:, int(left_pct*W):int(right_pct*W)] = (0, 200, 0)  # BGR Green (same as RGB)
    return frame

def split_bgr_frame(red_on_left=True):
    frame = blank_bgr()
    if red_on_left:
        frame[:, :W//2] = (0, 0, 255)  # BGR Red
        frame[:, W//2:] = (0, 200, 0)  # BGR Green
    else:
        frame[:, :W//2] = (0, 200, 0)  # BGR Green
        frame[:, W//2:] = (0, 0, 255)  # BGR Red
    return frame

# ── Test infrastructure ───────────────────────────────────────────────────────

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []

def check(name, condition, extra=""):
    status = PASS if condition else FAIL
    msg = f"  {status}  {name}"
    if extra:
        msg += f"  ({extra})"
    print(msg)
    results.append((name, condition))

# ══════════════════════════════════════════════════════════════════════════════
# 1. Enum sanity
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 1. Enum sanity ───────────────────────────────────────────────────")

check("DetectionStatus has WALLS_ON_CORRECT_SIDE", hasattr(DetectionStatus, "WALLS_ON_CORRECT_SIDE"))
check("DetectionStatus has WALLS_ON_WRONG_SIDE",   hasattr(DetectionStatus, "WALLS_ON_WRONG_SIDE"))
check("DetectionStatus has LEFT_WALL_VISIBLE",     hasattr(DetectionStatus, "LEFT_WALL_VISIBLE"))
check("DetectionStatus has RIGHT_WALL_VISIBLE",    hasattr(DetectionStatus, "RIGHT_WALL_VISIBLE"))
check("DetectionStatus has NONE",                  hasattr(DetectionStatus, "NONE"))
check("ColorDetectionStatus is a separate enum",   ColorDetectionStatus is not DetectionStatus)
check("Old color names are gone (no ONLY_RED)",    not hasattr(DetectionStatus, "ONLY_RED"))
check("Old color names are gone (no GREEN_LEFT_RED_RIGHT)",
      not hasattr(DetectionStatus, "GREEN_LEFT_RED_RIGHT"))

# ══════════════════════════════════════════════════════════════════════════════
# 2. color_to_detection_status  (left_wall_color = GREEN)
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 2. color_to_detection_status (left_wall=GREEN) ──────────────────")

cfg = get_config()
cfg.camera.left_wall_color = "GREEN"

check("ONLY_GREEN → LEFT_WALL_VISIBLE",
      color_to_detection_status(ColorDetectionStatus.ONLY_GREEN) == DetectionStatus.LEFT_WALL_VISIBLE)
check("ONLY_RED → RIGHT_WALL_VISIBLE",
      color_to_detection_status(ColorDetectionStatus.ONLY_RED) == DetectionStatus.RIGHT_WALL_VISIBLE)
check("GREEN_LEFT_RED_RIGHT → WALLS_ON_CORRECT_SIDE",
      color_to_detection_status(ColorDetectionStatus.GREEN_LEFT_RED_RIGHT) == DetectionStatus.WALLS_ON_CORRECT_SIDE)
check("RED_LEFT_GREEN_RIGHT → WALLS_ON_WRONG_SIDE (U-turn)",
      color_to_detection_status(ColorDetectionStatus.RED_LEFT_GREEN_RIGHT) == DetectionStatus.WALLS_ON_WRONG_SIDE)

print("\n─── 2b. color_to_detection_status (left_wall=RED) ───────────────────")
cfg.camera.left_wall_color = "RED"

check("ONLY_RED → LEFT_WALL_VISIBLE (red is left wall)",
      color_to_detection_status(ColorDetectionStatus.ONLY_RED) == DetectionStatus.LEFT_WALL_VISIBLE)
check("ONLY_GREEN → RIGHT_WALL_VISIBLE",
      color_to_detection_status(ColorDetectionStatus.ONLY_GREEN) == DetectionStatus.RIGHT_WALL_VISIBLE)
check("RED_LEFT_GREEN_RIGHT → WALLS_ON_CORRECT_SIDE",
      color_to_detection_status(ColorDetectionStatus.RED_LEFT_GREEN_RIGHT) == DetectionStatus.WALLS_ON_CORRECT_SIDE)
check("GREEN_LEFT_RED_RIGHT → WALLS_ON_WRONG_SIDE",
      color_to_detection_status(ColorDetectionStatus.GREEN_LEFT_RED_RIGHT) == DetectionStatus.WALLS_ON_WRONG_SIDE)

# Reset to GREEN for remaining tests
cfg.camera.left_wall_color = "GREEN"

# ══════════════════════════════════════════════════════════════════════════════
# 3. convert_to_hsv
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 3. convert_to_hsv ────────────────────────────────────────────────")

frame = red_bgr_frame()
hsv = convert_to_hsv(frame)
check("Returns np.ndarray",   isinstance(hsv, np.ndarray))
check("Same shape as input",  hsv.shape == frame.shape)
check("None input → None",    convert_to_hsv(None) is None)

# ══════════════════════════════════════════════════════════════════════════════
# 4. create_color_masks
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 4. create_color_masks ────────────────────────────────────────────")

mr, mg = create_color_masks(convert_to_hsv(red_bgr_frame()))
check("Red frame → mask_r has pixels",     np.count_nonzero(mr) > 0)
check("Red frame → mask_g is zero",        np.count_nonzero(mg) == 0)

mr2, mg2 = create_color_masks(convert_to_hsv(green_bgr_frame()))
check("Green frame → mask_g has pixels",   np.count_nonzero(mg2) > 0)
check("Green frame → mask_r is zero",      np.count_nonzero(mr2) == 0)

mr_n, mg_n = create_color_masks(None)
check("None input → (None, None)",         mr_n is None and mg_n is None)

# ══════════════════════════════════════════════════════════════════════════════
# 5. calculate_color_positions
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 5. calculate_color_positions ─────────────────────────────────────")

mr_l, _ = create_color_masks(convert_to_hsv(red_bgr_frame(0.0, 0.25)))
avg_r, avg_g = calculate_color_positions(mr_l, np.zeros((H, W), dtype=np.uint8))
check("Red on left quarter → avg_r < W/2", 0 < avg_r < W / 2, f"avg_r={avg_r:.1f}")
check("No green → avg_g == -1",            avg_g == -1)

mr_r, _ = create_color_masks(convert_to_hsv(red_bgr_frame(0.75, 1.0)))
avg_r2, _ = calculate_color_positions(mr_r, np.zeros((H, W), dtype=np.uint8))
check("Red on right quarter → avg_r > W/2", avg_r2 > W / 2, f"avg_r={avg_r2:.1f}")

# ══════════════════════════════════════════════════════════════════════════════
# 6. calculate_color_ratios
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 6. calculate_color_ratios ────────────────────────────────────────")

mr_full, mg_full = create_color_masks(convert_to_hsv(red_bgr_frame()))
rr, rg = calculate_color_ratios(mr_full, mg_full, W, H)
check("Full red → ratio_r ≈ 100%",  rr > 90, f"ratio_r={rr:.1f}%")
check("Full red → ratio_g ≈ 0%",   rg < 5,  f"ratio_g={rg:.1f}%")

mr_half, _ = create_color_masks(convert_to_hsv(red_bgr_frame(0.0, 0.5)))
rr2, _ = calculate_color_ratios(mr_half, np.zeros((H, W), dtype=np.uint8), W, H)
check("Half red → ratio_r ≈ 50%",  40 < rr2 < 60, f"ratio_r={rr2:.1f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 7. determine_detection_status
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 7. determine_detection_status ────────────────────────────────────")

offcenter = cfg.camera.offcenter

def get_status(frame):
    hsv = convert_to_hsv(frame)
    mr, mg = create_color_masks(hsv)
    avg_r, avg_g = calculate_color_positions(mr, mg)
    rr, rg = calculate_color_ratios(mr, mg, W, H)
    return determine_detection_status(W, offcenter, avg_r, avg_g, rr, rg)

s = get_status(blank_bgr())
check("Blank frame → NONE", s == DetectionStatus.NONE, f"got {s}")

s_rl = get_status(split_bgr_frame(red_on_left=True))
check("Red left / Green right → WALLS_ON_WRONG_SIDE [left_wall=GREEN]",
      s_rl == DetectionStatus.WALLS_ON_WRONG_SIDE, f"got {s_rl}")

s_gl = get_status(split_bgr_frame(red_on_left=False))
check("Green left / Red right → WALLS_ON_CORRECT_SIDE [left_wall=GREEN]",
      s_gl == DetectionStatus.WALLS_ON_CORRECT_SIDE, f"got {s_gl}")

s_only_g = get_status(green_bgr_frame())
check("Only green (full frame) → LEFT_WALL_VISIBLE",
      s_only_g == DetectionStatus.LEFT_WALL_VISIBLE, f"got {s_only_g}")

s_only_r = get_status(red_bgr_frame())
check("Only red (full frame) → RIGHT_WALL_VISIBLE",
      s_only_r == DetectionStatus.RIGHT_WALL_VISIBLE, f"got {s_only_r}")

# ══════════════════════════════════════════════════════════════════════════════
# 8. create_overlay_visualization
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 8. create_overlay_visualization ─────────────────────────────────")

frame_split = split_bgr_frame()
hsv_split = convert_to_hsv(frame_split)
mr_s, mg_s = create_color_masks(hsv_split)
avg_r_s, avg_g_s = calculate_color_positions(mr_s, mg_s)
vis = create_overlay_visualization(frame_split, mr_s, mg_s, avg_r_s, avg_g_s, DetectionStatus.NONE)

check("Returns np.ndarray",  isinstance(vis, np.ndarray))
check("Same shape as input", vis.shape == frame_split.shape)
check("None frame → None",
      create_overlay_visualization(None, mr_s, mg_s, 0, 0, DetectionStatus.NONE) is None)

# ══════════════════════════════════════════════════════════════════════════════
# 9. extract_info (end-to-end)
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 9. extract_info (end-to-end) ─────────────────────────────────────")

result = extract_info(split_bgr_frame(red_on_left=False), W, H)
check("Returns 6-tuple",                  len(result) == 6, f"len={len(result)}")
avg_r_e, avg_g_e, rr_e, rg_e, status_e, proc_e = result
check("avg_r is float",                   isinstance(avg_r_e, float))
check("avg_g is float",                   isinstance(avg_g_e, float))
check("ratio_r > 0",                      rr_e > 0, f"ratio_r={rr_e:.2f}%")
check("ratio_g > 0",                      rg_e > 0, f"ratio_g={rg_e:.2f}%")
check("status is DetectionStatus",        isinstance(status_e, DetectionStatus))
check("processing_results is dict",       isinstance(proc_e, dict))
check("processing_results has mask_r",   'mask_r' in proc_e)
check("Green left / Red right → WALLS_ON_CORRECT_SIDE",
      status_e == DetectionStatus.WALLS_ON_CORRECT_SIDE, f"got {status_e}")
check("None frame → safe NONE fallback",  extract_info(None, W, H)[4] == DetectionStatus.NONE)

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
passed = sum(1 for _, ok in results if ok)
total  = len(results)
print(f"  Results: {passed}/{total} tests passed")
if passed == total:
    print("  ✅ ALL TESTS PASSED — control_camera.py is working correctly.")
else:
    failed = [name for name, ok in results if not ok]
    print(f"  ❌ {total - passed} FAILED:")
    for f in failed:
        print(f"      • {f}")
print("=" * 60)
