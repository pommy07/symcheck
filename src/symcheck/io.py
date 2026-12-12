from pathlib import Path
import numpy as np

def read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
	lines = Path(path).read_text(encoding="utf-8").splitlines()
	n_atoms = int(lines[0].strip())

	symbols: list[str] = []
	rows: list[list[float]] = []
	for line in lines[2 : 2 + n_atoms]:
		parts = line.split()
		if not parts:
			continue
		symbols.append(parts[0])
		rows.append([float(x) for x in parts[1:4]])

	if len(symbols) != n_atoms:
		raise ValueError(f"Expected {n_atoms} atoms, found {len(symbols)}")

	return symbols, np.array(rows, dtype=float)
