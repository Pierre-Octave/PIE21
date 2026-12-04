# Logs — LiDAR Analysis & Calibration Tools

This folder contains **offline analysis scripts** for replaying and debugging LiDAR data recorded from the car, along with raw log data from driving sessions.

## Scripts

| Script | Purpose |
|--------|---------|
| `lidar_analysis.py` | Interactive polar + linear visualizer with free-space shading, obstacle metrics, and live kernel tuning (`A`/`S` keys). |
| `lidar_calibration_sim.py` | Simulates LiDAR physics to study how kernel size affects obstacle detection at different distances. |
| `lidar_log_analysis.py` | Parses raw `.log` files (from `voiture_logger.py`) into a Cartesian scatter plot. Usage: `python lidar_log_analysis.py <path_to_Lidar.log>` |
| `calibration_guide.md` | Step-by-step guide for tuning `CONVOLUTION_SIZE` for qualification. |

## Data Layout

```
logs/
├── lidar_data/                       # LiDAR CSV recordings
│   └── lidar_2026-02-19_14-57-53.csv
├── 2026-XX-XX/                       # Raw .log session folders
│   └── HH-MM-SS/
│       ├── Lidar.log
│       ├── PWM.log
│       ├── config.json
│       └── main.log
├── lidar_analysis.py
├── lidar_calibration_sim.py
├── lidar_log_analysis.py
└── calibration_guide.md
```

## Quick Start

```bash
cd VoitureAutonome/logs

# 1. Edit FILE_PATH at the top of lidar_analysis.py to point to your CSV
# 2. Run the visualizer
python lidar_analysis.py

# Or for raw .log files:
python lidar_log_analysis.py 2026-01-08/21-41-13/Lidar.log
```

### Controls (lidar_analysis.py)
| Key | Action |
|-----|--------|
| `→` / `←` | Next / previous frame |
| `↑` / `↓` | ±10 frames |
| `A` / `-` | Decrease convolution kernel |
| `S` / `+` | Increase convolution kernel |

## Parameters

The analysis scripts automatically load parameters from `code/new-config.json`:

| Parameter | Default | Source |
|-----------|---------|--------|
| `HITBOX_W` | 0.11 | `new-config.json` |
| `HITBOX_H1` | 0.11 | `new-config.json` |
| `HITBOX_H2` | 0.31 | `new-config.json` |
| `CONVOLUTION_SIZE` | 71 | `new-config.json` |
| `FIELD_OF_VIEW_DEG` | 180 | `new-config.json` |

If you change these values on the car, update the corresponding constants at the top of `lidar_analysis.py`.

## Dependencies

```bash
pip install pandas numpy matplotlib scipy
```
