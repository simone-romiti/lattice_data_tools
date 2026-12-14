""" Testing the implementation of the Luescher Zeta function Z_00"""

import matplotlib.pyplot as plt
import numpy as np
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # parent of the repository: makes `import lattice_data_tools` work
from lattice_data_tools.gm2.HVP.Z_00_function import Z_00_Calculator


