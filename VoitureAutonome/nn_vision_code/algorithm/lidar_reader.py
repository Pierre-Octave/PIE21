"""LiDAR reader bridge for vision_code scripts.

Exports ``RPLidarReader`` from ``code/interface_lidar.py`` while running from
``vision_code/``.
"""

import sys
import os

# Add CODE directory to path to import the actual implementation.
code_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "code")
)

if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

# Import the actual RPLidarReader from CODE/interface_lidar.py
try:
    from interface_lidar import RPLidarReader
    print(f"✓ RPLidarReader imported from CODE/interface_lidar.py")
except ImportError as e:
    print(f"✗ Failed to import RPLidarReader from CODE directory: {e}")
    print(f"  CODE dir: {code_dir}")
    print(f"  sys.path[0:3]: {sys.path[:3]}")
    raise

# Re-export for convenience
__all__ = ['RPLidarReader']
