from pathlib import Path
import numpy as np
import pytest
from symcheck.io import read_xyz
from symcheck.inertia import classify_rotor, principal_axes

@pytest.mark.parametrize(
	("filename", "expected_rotor"),
	[
		("h2o.xyz", "asymmetric"),
		("nh3.xyz", "symmetric"),
		("sf4.xyz", "asymmetric"),
		("xef4.xyz", "symmetric"),
		("allene.xyz", "symmetric"),
		("co2.xyz", "linear"),
		("ch4.xyz", "spherical"),
		("sf6.xyz", "spherical")
	],
)

def test_rotor_classification(filename: str, expected_rotor: str):
	symbols, coords = read_xyz(Path("data") / filename)
	moments, axes = principal_axes(symbols, coords)
	assert classify_rotor(moments) == expected_rotor
	assert np.allclose(axes.T @ axes, np.eye(3), atol=1e-12)


		