# testing the nested dictionary routines

import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # parent of the repository: makes `import lattice_data_tools` work
from lattice_data_tools.dictionaries import NestedDict, nested_dict

d_old = nested_dict()
d_new = NestedDict()

d_old["a"]["b"] = 1
d_new["ciao"]["h"]["g"] = 30
d_new["hello"]["a"]["k"] = "abcdef"

# print(d_old)

key_combs = NestedDict.key_combinations(d_new)
NestedDict.loop_over_key_combinations(key_combs, fun= lambda k1, k2, k3: print(k1, k2, k3))

d2 = NestedDict()
d2 = d_new
