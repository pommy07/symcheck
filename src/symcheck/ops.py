import numpy as np
from scipy.spatial.distance import cdist

def _unit(axis: np.ndarray) -> np.ndarray:
    vec = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        raise ValueError("Axis vector must be non-zero")
    return vec / norm

def rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Proper rotation C(Axis, angle) via Rodrigues' formula."""
    u = _unit(axis)
    ux, uy, uz = u
    k = np.array([
        [0.0, -uz, uy],
        [uz, 0.0, -ux],
        [-uy, ux, 0.0],
    ])
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return c*np.eye(3) + s*k + (1.0-c)*np.outer(u,u)

def reflection_matrix(normal: np.ndarray) -> np.ndarray:
    """Householder reflection sigma across the plane orthogonal to normal."""
    n = _unit(normal)
    return np.eye(3) - 2.0*np.outer(n, n)

def inversion_matrix() -> np.ndarray:
    return -np.eye(3)

def improper_rotation_matrix(axis: np.ndarray, order: int) -> np.ndarray:
    """Improper rotation S_n = sigma_h @ C_n about axis."""
    sigma_h = reflection_matrix(axis)
    c_n = rotation_matrix(axis, 2.0*np.pi / order)
    return sigma_h @ c_n

def is_symmetry_operation(
    symbols: list[str],
    centered_coords: np.ndarray,
    op_matrix: np.ndarray,
    tol: float = 1e-2,
) -> bool:
    """Return True if op_matrix maps every atom onto an identical element."""
    transformed = centered_coords @ op_matrix.T
    dists = cdist(transformed, centered_coords)

    sym_array = np.array(symbols)
    same_element = sym_array[:, None] == sym_array[None, :]
    masked = np.where(same_element, dists, np.inf)
    return bool(np.all(masked.min(axis=1) < tol))