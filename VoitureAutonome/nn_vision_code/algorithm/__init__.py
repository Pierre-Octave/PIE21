"""Compatibility package for vision_code.

When scripts are launched from ``vision_code/``, ``algorithm`` resolves to this
package first.  Extend its search path so imports like ``algorithm.interfaces``
and ``algorithm.constants`` can also be resolved from ``code/algorithm``.
"""

from __future__ import annotations

import os
import sys


_HERE = os.path.dirname(os.path.abspath(__file__))
_VISION_CODE_DIR = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(_VISION_CODE_DIR)
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
_CODE_ALGO_DIR = os.path.join(_CODE_DIR, "algorithm")

# Ensure top-level imports such as `import interface_lidar` work from vision_code.
if _CODE_DIR not in sys.path:
	sys.path.insert(0, _CODE_DIR)

# Make this package also look into code/algorithm for submodules.
if os.path.isdir(_CODE_ALGO_DIR) and _CODE_ALGO_DIR not in __path__:
	__path__.append(_CODE_ALGO_DIR)

