from pathlib import Path 
import pytest
from symcheck.io import read_xyz
from symcheck.point_group import detect_point_group

@pytest.mark.parametrize(
    ("filename", "expected_group"),
    [
        ("h2o.xyz", "C2v"),
        ("nh3.xyz", "C3v"),
        ("sf4.xyz", "C2v"),
        ("xef4.xyz", "D4h"),
        ("allene.xyz", "D2d"),
        ("co2.xyz", "Dinfh"),
        ("ch4.xyz", "Td"),
        ("sf6.xyz", "Oh"),
    ],
)
def test_starter_point_groups(filename: str, expected_group: str):
    symbols, coords=read_xyz(Path("data")/ filename)
    assert detect_point_group(symbols, coords) == expected_group