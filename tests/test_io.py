from pathlib import Path
import numpy as np
import pytest
from symcheck.io import read_xyz

@pytest.mark.parametrize(
	("filename", "expected_atoms"),
	[
		("h2o.xyz", 3),
		("nh3.xyz", 4),
		("sf4.xyz", 5),
		("xef4.xyz", 5),
		("allene.xyz", 7),
		("co2.xyz", 3),
		("ch4.xyz", 5),
		("sf6.xyz", 7)
	],
)

def test_read_starter_molecules(filename: str, expected_atoms: int):
	symbols, coords = read_xyz(Path("data") / filename)
	assert len(symbols) == expected_atoms
	assert coords.shape == (expected_atoms, 3)
	assert coords.dtype == np.float64