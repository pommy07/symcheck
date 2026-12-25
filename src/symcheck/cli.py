import argparse
from pathlib import Path 
from symcheck.inertia import classify_rotor, principal_axes
from symcheck.io import read_xyz
from symcheck.point_group import detect_point_group, list_symmetry_operations

def main () -> None:
    parser = argparse.ArgumentParser(
        prog = "symcheck",
        description= "Detect the Schoenflies point group of a molecule from an .xyz file",
    )
    parser.add_argument("xyz_file", type=Path, help="Path to the .xyz coordinate file")
    parser.add_argument(
        "-t", "--tol", type=float, default=1e-2, help="Symmetry distance tolerance in Angstroms(default:0.01)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show rotor type and principal moments of inertia"
    )
    parser.add_argument(
        "--list-ops", action="store_true", help="List detected symmetry operations"
    )
    args = parser.parse_args()

    symbols, coords = read_xyz(args.xyz_file)
    group = detect_point_group(symbols, coords, tol=args.tol)

    print(f"{args.xyz_file.name}: {group}")
    if args.verbose:
        moments, _ = principal_axes(symbols, coords)
        rotor = classify_rotor(moments)
        print(f" Atoms: {len(symbols)}")
        print(f" Rotor: {rotor}")
        print(f" Moments: {moments[0]:.4f}, {moments[1]:.4f}, {moments[2]:.4f}")

    if args.list_ops:
        ops = list_symmetry_operations(symbols, coords, tol=args.tol)
        print(f"  Ops:   {', '.join(ops)}")
if __name__ == "__main__":
    main ()