import numpy as np
from scipy.linalg import eigh

ATOMIC_MASSES: dict[str, float] = {
	"H": 1.008,
    "B": 10.81,
	"C": 12.011,
	"N": 14.007,
	"O": 15.999,
	"F": 18.998,
    "Si": 28.085,
    "P": 30.974,
	"S": 32.06,
	"Cl": 35.45,
    "As": 74.922,
    "Se": 78.971,
    "Br": 79.904,
    "I": 126.904,
    "Xe": 131.293,
    "Sc": 44.956,
    "Ti": 47.867,
    "V": 50.942,
    "Cr": 51.996,
    "Mn": 54.938,
    "Fe": 55.845,
    "Co": 58.933,
    "Ni": 58.693,
    "Cu": 63.546,
    "Zn": 65.38,
    "Pd": 106.42,
    "Ag": 107.868,
    "Pt": 195.084,
    "Au": 196.967,
}

def center_of_mass(symbols: list[str], coords: np.ndarray) -> np.ndarray:
	m= np.array([ATOMIC_MASSES[s] for s in symbols], dtype=float)
	return (m[:, None] * coords).sum(axis=0) / m.sum()

def shift_to_com(symbols: list[str], coords: np.ndarray) -> np.ndarray:
	return coords - center_of_mass(symbols, coords)

def inertia_tensor(symbols: list[str], coords: np.ndarray) -> np.ndarray:
	shifted = shift_to_com(symbols, coords)
	m = np.array([ATOMIC_MASSES[s] for s in symbols], dtype=float)
	r2 = np.sum(shifted ** 2, axis=1)
	diag = np.sum(m * r2) * np.eye(3)
	outer = (m[:, None] * shifted).T @ shifted
	return diag - outer

def principal_axes(
	symbols: list[str], coords: np.ndarray
	) -> tuple[np.ndarray, np.ndarray]:
	tensor = inertia_tensor(symbols, coords)
	moments, axes = eigh(tensor)
	return moments, axes

def classify_rotor(moments: np.ndarray, rel_tol: float = 1e-3) -> str:
	ia,ib,ic = moments
	scale = max(ic, 1e-12)
	if ia / scale < rel_tol and abs(ib-ic) / scale < rel_tol:
		return "linear"
	if abs(ic-ia) / scale < rel_tol:
		return "spherical"
	if abs(ib-ia) / scale < rel_tol or abs(ic-ib) / scale < rel_tol:
		return "symmetric"
	return "asymmetric"
	