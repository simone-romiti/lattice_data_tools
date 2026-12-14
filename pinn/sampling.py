"""Backwards-compatible import shim for the sampling helpers.

The implementations live in :mod:`lattice_data_tools.pinn.sample`.
"""

from .sample import haar_configs, langevin_configs, wilson_log_p

__all__ = ["haar_configs", "langevin_configs", "wilson_log_p"]
