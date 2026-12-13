import numpy as np
from mpi4py import MPI

from .cg import conjugate_gradient_method
from .grid import Grid, product
from reference.problem import reference


def check(comm, m, n, alpha, zero=False):
    a = b = x = None
    if not comm.rank:
        rng = np.random.default_rng(m * 100 + n)
        a = rng.normal(size=(m, n))
        b = np.zeros(m) if zero else rng.normal(size=m)
        x = rng.normal(size=n)
    g = Grid(comm, a)
    xp = g.scatter(x, columns=True)
    bp = g.scatter(b, columns=False)
    ax = g.gather(product(g.block, xp, g.row, g.col), columns=False)
    atb = g.gather(product(g.block.T, bp, g.col, g.row), columns=True)
    answer, _, steps = conjugate_gradient_method(
        g, bp, g.row, g.col, 1e-11, alpha)
    g.close()
    if not comm.rank:
        np.testing.assert_allclose(ax, a @ x, atol=1e-12)
        np.testing.assert_allclose(atb, a.T @ b, atol=1e-12)
        np.testing.assert_allclose(answer, reference(a, b, alpha),
                                   atol=1e-9, rtol=1e-9)
        assert not zero or steps == 0


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    for args in [(11, 5, 0), (3, 7, 0.1), (2, 1, 0), (8, 4, 0, True)]:
        check(world, *args)
    if not world.rank:
        print(f"p={world.size}: Ax, transpose, CG OK")
