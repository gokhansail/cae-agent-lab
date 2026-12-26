"""Shared helpers of the feature_*.py modules (plain Python, no VTK-specific shortcuts).

Everything here is computed straight from the loaded mesh and the CSV, so the
expected values never depend on a solution. The data is built once per run.
"""
import time

from test_base_project import bracket, csv_rows, surface  # noqa: F401  (re-exported)

_CACHE = {}


def points(grid):
    """All node coordinates as a list of tuples."""
    if "points" not in _CACHE:
        _CACHE["points"] = [grid.GetPoint(i) for i in range(grid.GetNumberOfPoints())]
    return _CACHE["points"]


def corners(grid):
    """The four node numbers of every element, as one flat list (the bracket is all tetrahedra)."""
    if "corners" not in _CACHE:
        conn = grid.GetCells().GetConnectivityArray()
        flat = [conn.GetValue(i) for i in range(conn.GetNumberOfTuples())]
        assert len(flat) == 4 * grid.GetNumberOfCells(), "the bracket is expected to be all tetrahedra"
        _CACHE["corners"] = flat
    return _CACHE["corners"]


def match_points(got, want, tolerance=1e-3):
    """Pair every point of got with a different point of want within the tolerance (a solution
    may keep its points in single precision). Returns the matching want indices, or None."""
    free = list(range(len(want)))
    matched = []
    for p in got:
        for k in free:
            if all(abs(a - b) <= tolerance for a, b in zip(p, want[k])):
                free.remove(k)
                matched.append(k)
                break
        else:
            return None
    return matched


def in_box(p, box):
    return (box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3] and box[4] <= p[2] <= box[5])


def nodes_in_box(grid, box):
    return [i for i, p in enumerate(points(grid)) if in_box(p, box)]


def elements_with_nodes_in(grid, node_set):
    flat = corners(grid)
    return [c for c in range(grid.GetNumberOfCells())
            if flat[4 * c] in node_set and flat[4 * c + 1] in node_set
            and flat[4 * c + 2] in node_set and flat[4 * c + 3] in node_set]


def boxes(grid, count=20):
    """Deterministic boxes that each cover roughly a third to a half of the part."""
    b = grid.GetBounds()
    dx, dy, dz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
    result = []
    for k in range(count):
        a = k / (2.0 * count)
        result.append((b[0] + a * dx, b[0] + (a + 0.5) * dx,
                       b[2] + (k % 4) * 0.05 * dy, b[3],
                       b[4], b[5] - (k % 5) * 0.05 * dz))
    return result


def timed_calls(test, function, arguments, limit):
    """Call function(*args) for every args in arguments; fail as soon as the total passes limit seconds.

    Returns the list of results.
    """
    results = []
    start = time.perf_counter()
    for args in arguments:
        results.append(function(*args))
        elapsed = time.perf_counter() - start
        test.assertLess(elapsed, limit, f"too slow: {len(results)} of {len(arguments)} calls took "
                                        f"{elapsed:.1f} s, the limit is {limit} s")
    return results
