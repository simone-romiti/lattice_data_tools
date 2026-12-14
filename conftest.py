"""Pytest bootstrap for the flat layout of this repository.

The repository root *is* the package `lattice_data_tools`. For
`import lattice_data_tools` to work, the *parent* of the repository must be on
`sys.path`. This is automatic when the package is installed
(`pip install -e .`); the fallback below covers running the tests from a
plain git clone without installation.
"""

import sys
from pathlib import Path

_REPO_PARENT = Path(__file__).resolve().parent.parent
if str(_REPO_PARENT) not in sys.path:
    sys.path.insert(0, str(_REPO_PARENT))
