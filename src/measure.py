import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from reference.problem import scatter_rows
from reference.solver import solve
from .grid import Grid, grid_size
from .cg import conjugate_gradient_method

CASES = {"A": (20000, 200, 4101), "B": (8000, 500, 4102),
         "C": (2000, 1000, 4103)}
METHODS = ["3-1", "3-2", "2D"]


def run(comm, case, m, n, seed, rows):
    a = b = x = eps = None
    if comm.rank == 0:
        rng = np.random.default_rng(seed)
        a = rng.integers(-5, 6, (m, n), dtype=np.int8).astype(np.float64)
        x = np.random.default_rng(seed + 100).normal(size=n)
        b = a @ x
        eps = 1e-8 * np.linalg.norm(a.T @ b)
    eps = comm.bcast(eps)
    local_a, local_b = scatter_rows(comm, a, b)
    g = Grid(comm, a)
    part = g.scatter(b, columns=False)
    for trial in range(6):
        shift = trial % 3
        for method in METHODS[shift:] + METHODS[:shift]:
            if method == "2D":
                answer, seconds, steps = conjugate_gradient_method(
                    g, part, g.row, g.col, eps)
            else:
                version = "full" if method == "3-1" else "replicated"
                result = solve(comm, local_a, local_b, version, epsilon=eps)
                answer, seconds, steps = result.x, result.seconds, result.steps
            ok = None
            if comm.rank == 0:
                error = np.linalg.norm(answer - x) / np.linalg.norm(x)
                ok = bool(error < 1e-6 and 0 < steps <= n)
                if trial:
                    rows.append((case, m, n, comm.size, method, trial,
                                 seconds, steps, error))
            if not comm.bcast(ok):
                raise AssertionError((case, method, trial))
    g.close()
    if not comm.rank:
        print(f"p={comm.size} {case} OK", flush=True)


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    grid_size(world)
    rows = []
    for case, params in CASES.items():
        run(world, case, *params, rows)
    if world.rank == 0:
        path = Path(f"report/p{world.size}.csv")
        with path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("case M N p method trial seconds steps error".split())
            writer.writerows(rows)
