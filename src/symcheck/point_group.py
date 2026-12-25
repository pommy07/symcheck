import numpy as np 
from symcheck.inertia import classify_rotor, principal_axes, shift_to_com
from symcheck.ops import (
    improper_rotation_matrix,
    inversion_matrix,
    is_symmetry_operation,
    reflection_matrix,
    rotation_matrix,
)

def _unique_unit_vectors(vectors: list[np.ndarray], tol: float = 1e-3) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for raw in vectors:
        norm = np.linalg.norm(raw)
        if norm < 1e-8:
            continue
        u=raw/norm
        if not any(abs(np.dot(u, existing))> 1.0 - tol for existing in unique):
            unique.append(u)
    return unique

def _candidate_c2_axes(
    symbols: list[str],
    centered: np.ndarray,
    principal: np.ndarray,
    z_axis: np.ndarray,
) -> list[np.ndarray]:
    raw: list[np.ndarray] = [principal[:, i] for i in range(3)]
    n_atoms = len(symbols)
    for i in range(n_atoms):
        if symbols[i] == symbols[i]:
            raw.append(centered[i])
        for j in range(i+1, n_atoms):
            if symbols[i] == symbols[j]:
                raw.append(centered[i] + centered[j])
    perp = [v for v in raw if np.linalg.norm(v) > 1e-8 and abs(np.dot(v/np.linalg.norm(v), z_axis))< 1e-2]
    return _unique_unit_vectors(perp)

def _candidate_mirror_normals(
    symbols: list[str],
    centered: np.ndarray,
    principal: np.ndarray,
    z_axis: np.ndarray,
)-> list[np.ndarray]:
    raw: list[np.ndarray] = [principal[:, i] for i in range(3)]
    n_atoms = len(symbols)
    for i in range(n_atoms):
        for j in range(i+1, n_atoms):
            if symbols[i] == symbols[j]:
                raw.append(centered[i] - centered[j])
                raw.append(np.cross(centered[i], centered[j]))
    perp = [v for v in raw if np.linalg.norm(v) > 1e-8 and abs(np.dot(v/np.linalg.norm(v), z_axis))< 1e-2]
    return _unique_unit_vectors(perp)

def detect_point_group(
    symbols: list[str],
    coords: np.ndarray,
    tol: float = 1e-2,
) -> str:
    centered = shift_to_com(symbols, coords)
    moments, axes = principal_axes(symbols, coords)
    rotor = classify_rotor(moments)
    has_inv = is_symmetry_operation(symbols, centered, inversion_matrix(), tol=tol)

    if rotor == "linear":
        return "Dinfh" if has_inv else "Cinfv"

    if rotor == "spherical":
        if has_inv:
            c4_found = any(
                is_symmetry_operation(
                    symbols, centered, rotation_matrix(axes[:, i], np.pi / 2.0), tol=tol
                )
                for i in range(3)
            )
            return "Oh" if c4_found else "Ih"
        return "Td"

    if rotor == "symmetric":
        ia, ib, ic = moments
        unique_idx = 0 if abs(ic - ib) < abs(ib - ia) else 2
        z_axis = axes[:, unique_idx]
        n = 1
        for order in range(8, 1, -1):
            cn = rotation_matrix(z_axis, 2.0 * np.pi / order)
            if is_symmetry_operation(symbols, centered, cn, tol=tol):
                n = order
                break
    else:
        c2_principal = [
            axes[:, i]
            for i in range(3)
            if is_symmetry_operation(
                symbols, centered, rotation_matrix(axes[:, i], np.pi), tol=tol
            )
        ]
        if len(c2_principal) == 3:
            n=2
            z_axis = axes[:, 2]
        elif len(c2_principal) == 1:
            n=2
            z_axis = c2_principal[0]
        else:
            if has_inv:
                return "Ci"
            normals = _unique_unit_vectors(
                [axes[:, i] for i in range(3)]
                + [
                    centered[i] - centered[j]
                    for i in range(len(symbols))
                    for j in range(i+1, len(symbols))
                    if symbols[i] == symbols[j]
                ]
            )
            if any(
                is_symmetry_operation(symbols, centered, reflection_matrix(v), tol=tol)
                for v in normals
            ):
                return "Cs"
            return "C1"
    
    c2_perp = [
        u 
        for u in _candidate_c2_axes(symbols, centered, axes, z_axis)
        if is_symmetry_operation(symbols, centered, rotation_matrix(u, np.pi), tol=tol)
    ]
    has_sigma_h = is_symmetry_operation(
        symbols, centered, reflection_matrix(z_axis), tol=tol
    )
    sigma_v = [
        u
        for u in _candidate_mirror_normals(symbols, centered, axes, z_axis)
        if is_symmetry_operation(symbols, centered, reflection_matrix(u), tol=tol)
    ]

    if len(c2_perp) >= n:
        if has_sigma_h:
            return f"D{n}h"
        if is_symmetry_operation(
            symbols, centered, improper_rotation_matrix(z_axis, 2*n), tol=tol
        ):
            return f"D{n}d"
        return f"D{n}"
    
    if has_sigma_h:
        return f"C{n}h"
    if len(sigma_v) >= n:
        return f"C{n}v"
    if is_symmetry_operation(
        symbols, centered, improper_rotation_matrix(z_axis, 2*n), tol=tol
    ):
        return f"S{2*n}"
    return f"C{n}"

def list_symmetry_operations(
    symbols: list[str], coords: np.ndarray, tol: float = 1e-2
 ) -> list[str]:
    """Return a summary list of key symmetry operations detected."""
    centered = shift_to_com(symbols, coords)
    moments, axes = principal_axes(symbols, coords)
    rotor = classify_rotor(moments)
    ops = ["E"]

    if is_symmetry_operation(symbols, centered, inversion_matrix(), tol=tol):
        ops.append("i")

    if rotor == "linear":
        ops.append("Cinf")
        if "i" in ops:
            ops.append("sigma_h")
        return ops
    
    if rotor == "spherical":
        if any(
            is_symmetry_operation(
                symbols, centered, rotation_matrix(axes[:, i], np.pi/2.0), tol=tol
            )
            for i in range(3)
        ):
            ops.append("C4 (x3)")
        ops.append("C3 (multiple)")
        return ops

    for idx in range(3):
        axis = axes[:, idx]
        for order in (6,4,3,2):
            if is_symmetry_operation(
                symbols, centered, rotation_matrix(axis, 2.0 * np.pi / order), tol=tol
            ):
                ops.append(f"C{order} (axis {idx + 1})")
                break

    return ops