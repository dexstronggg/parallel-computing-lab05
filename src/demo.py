import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .grid import Grid, product, grid_size
from .cg import conjugate_gradient_method


def read(directory):
    m, n = map(int, (directory / "in.dat").read_text().split())
    if min(m, n) < 1:
        raise ValueError("M and N must be positive")
    a = np.loadtxt(directory / "AData.dat").reshape(m, n)
    x = np.loadtxt(directory / "xData.dat").reshape(n)
    if not (np.isfinite(a).all() and np.isfinite(x).all()):
        raise ValueError("Input must be finite")
    return a, x


def main(comm, directory):
    grid_size(comm)
    a = x = error = None
    if comm.rank == 0:
        try:
            a, x = read(directory)
        except (ValueError, OSError) as exc:
            error = str(exc)
    error = comm.bcast(error)
    if error:
        raise SystemExit(error)
    g = Grid(comm, a)
    part = g.scatter(x, columns=True)
    b = product(g.block, part, g.row, g.col)
    result = g.gather(b, columns=False)
    answer, _, steps = conjugate_gradient_method(g, b, g.row, g.col, 1e-10)
    g.close()
    if comm.rank == 0:
        np.testing.assert_allclose(result, a @ x, atol=1e-10)
        np.savetxt("Results_parallel.dat", result, fmt="%.16g")
        np.savetxt("Results_cg.dat", answer, fmt="%.16g")
        print("Ax =", result, "CG =", answer, "steps =", steps)


if __name__ == "__main__":
    main(MPI.COMM_WORLD, Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
