from pathlib import Path
import numpy as np
from symcheck.io import read_xyz
from symcheck.inertia import shift_to_com
from symcheck.ops import (
        improper_rotation_matrix,
        inversion_matrix,
        is_symmetry_operation,
)

def test_inversion_presence():
    for fname, expected in [
        ("xef4.xyz", True),
        ("co2.xyz", True),
        ("H2o.xyz", False),
        ("nh3.xyz", False),
    ]:
        symbols, coords = read_xyz(Path("data")/ fname)
        centered = shift_to_com(symbols, coords)
        assert is_symmetry_operation(symbols, centered, inversion_matrix()) is expected

def test_allene_has_s4_along_z():
    symbols, coords = read_xyz(Path("data/allene.xyz"))
    centered = shift_to_com(symbols, coords)
    s4 = improper_rotation_matrix(np.array([0.0, 0.0, 1.0]),4)
    assert is_symmetry_operation(symbols, centered, s4) is True