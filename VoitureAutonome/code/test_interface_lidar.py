"""
test_interface_lidar.py
=======================
Unit tests for interface_lidar.py (no real LiDAR hardware needed).

Run with:
    ../.venv/bin/python3 test_interface_lidar.py
"""

import sys, os, time, csv, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from unittest.mock import patch, MagicMock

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

# ── Patch RPLidar globally so no serial port is ever opened ──────────────────
_rplidar_patcher = patch("interface_lidar.RPLidar")
MockRPLidar = _rplidar_patcher.start()
MockRPLidar.return_value.iter_scans.return_value = iter([])


# ══════════════════════════════════════════════════════════════════════════════
# 1. LidarDataRecorder
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 1. LidarDataRecorder ─────────────────────────────────────────────")

from interface_lidar import LidarDataRecorder

tmpdir = tempfile.mkdtemp()
rec = LidarDataRecorder(output_dir=tmpdir, angular_resolution=360)

check("CSV file created on disk",            rec.filepath.exists())
check("filepath inside output_dir",          str(rec.filepath).startswith(tmpdir))
check("filename starts with 'lidar_'",       rec.filepath.name.startswith("lidar_"))
check("filename ends with .csv",             rec.filepath.suffix == ".csv")

data = np.random.rand(360)
rec.record(data)
rec.close()

with open(rec.filepath) as f:
    rows = list(csv.reader(f))

check("CSV has 2 rows (header + 1 data)",    len(rows) == 2)
check("Header has 361 columns (ts + 360)",   len(rows[0]) == 361)
check("Header[0] == 'timestamp'",            rows[0][0] == "timestamp")
check("Data row has 361 columns",            len(rows[1]) == 361)

try:
    rec.close()
    check("Double close() does not raise",   True)
except Exception as e:
    check("Double close() does not raise",   False, str(e))


# ══════════════════════════════════════════════════════════════════════════════
# 2. RPLidarReader __init__ — config fallback & structure
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 2. RPLidarReader init (no hardware) ──────────────────────────────")

import multiprocessing as mp
from config_loader import get_config
from interface_lidar import RPLidarReader

cfg = get_config()

reader = RPLidarReader(port="/dev/ttyUSB0_FAKE", baudrate=256000)

check("reader.port set from argument",           reader.port == "/dev/ttyUSB0_FAKE")
check("reader.baudrate set from argument",       reader.baudrate == 256000)
check("heading_offset_deg from config",          reader.heading_offset_deg == cfg.lidar.heading_offset_deg)
check("fov_filter from config",                  reader.fov_filter == cfg.lidar.fov_filter)
check("point_timeout_ms from config",            reader.point_timeout_ms == cfg.lidar.point_timeout_ms)

check("last_lidar_read is mp.Array (shared)",    hasattr(reader.last_lidar_read, 'get_lock'))
check("last_lidar_update is mp.Value (shared)",  hasattr(reader.last_lidar_update, 'get_lock'))
check("stop_event is mp.Event",                  hasattr(reader.stop_event, 'set'))

# KEY CHECK: recorder must NOT exist on parent object (it lives in child process)
check("NO self.recorder on parent (isolation fix)",
      not hasattr(reader, 'recorder'),
      "recorder must live only in the child process")
check("_log_dir attribute exists on parent",     hasattr(reader, '_log_dir'))

check("background process started",              reader._lidar_process is not None)
check("background process is alive",             reader._lidar_process.is_alive())


# ══════════════════════════════════════════════════════════════════════════════
# 3. get_lidar_data — shape, dtype, shared memory R/W
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 3. get_lidar_data ────────────────────────────────────────────────")

reader2 = RPLidarReader(port="/dev/null", baudrate=115200)

data = reader2.get_lidar_data()
check("Returns np.ndarray",                  isinstance(data, np.ndarray))
check("Shape is (360,)",                     data.shape == (360,))
check("dtype is float",                      np.issubdtype(data.dtype, np.floating))
check("All zeros initially (no sensor)",     np.all(data == 0.0))

# Write directly to shared memory and read back
with reader2.last_lidar_read.get_lock():
    reader2.last_lidar_read[42]  = 1.234
    reader2.last_lidar_read[180] = 2.5

data2 = reader2.get_lidar_data()
check("Shared mem write → get_lidar_data reads it",
      abs(data2[42] - 1.234) < 1e-6 and abs(data2[180] - 2.5) < 1e-6,
      f"[42]={data2[42]:.4f}, [180]={data2[180]:.4f}")

# get_lidar_data must return a COPY, not a reference
data2[42] = 999.0
data3 = reader2.get_lidar_data()
check("get_lidar_data returns a copy (not a view)",
      abs(data3[42] - 1.234) < 1e-6,
      f"expected 1.234, got {data3[42]:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. stop() — clean shutdown
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 4. stop() ────────────────────────────────────────────────────────")

reader3 = RPLidarReader(port="/dev/null", baudrate=115200)
time.sleep(0.2)

try:
    reader3.stop()
    check("stop() does not raise",           True)
except Exception as e:
    check("stop() does not raise",           False, str(e))

time.sleep(0.4)
check("stop_event set after stop()",         reader3.stop_event.is_set())
check("process dead after stop()",           not reader3._lidar_process.is_alive())


# ══════════════════════════════════════════════════════════════════════════════
# 5. Config fallback — no legacy constant reference
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 5. Config fallback (no LIDAR_BAUDRATE) ───────────────────────────")

import inspect, interface_lidar as _il
src = inspect.getsource(_il)

check("No 'LIDAR_BAUDRATE' reference in source",  "LIDAR_BAUDRATE" not in src)
check("__main__ uses config.lidar.port",           "config.lidar.port" in src)
check("__main__ uses config.lidar.baudrate",       "config.lidar.baudrate" in src)
check("__main__ uses field_of_view_deg",           "config.lidar.field_of_view_deg" in src)


# ══════════════════════════════════════════════════════════════════════════════
# 6. LiDarInterface contract
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── 6. LiDarInterface contract ───────────────────────────────────────")

from algorithm.interfaces import LiDarInterface

check("RPLidarReader subclasses LiDarInterface",  issubclass(RPLidarReader, LiDarInterface))
check("get_lidar_data() is implemented",
      callable(getattr(RPLidarReader, "get_lidar_data", None)))
check("stop() is implemented",
      callable(getattr(RPLidarReader, "stop", None)))


# ── Cleanup ───────────────────────────────────────────────────────────────────
_rplidar_patcher.stop()
for r in [reader, reader2, reader3]:
    try:
        if not r.stop_event.is_set():
            r.stop()
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
passed = sum(1 for _, ok in results if ok)
total  = len(results)
print(f"  Results: {passed}/{total} tests passed")
if passed == total:
    print("  ✅ ALL TESTS PASSED — interface_lidar.py is working correctly.")
else:
    failed_list = [name for name, ok in results if not ok]
    print(f"  ❌ {total - passed} FAILED:")
    for f in failed_list:
        print(f"      • {f}")
print("=" * 60)
