"""Implementasi Northwest Corner Method (NWC) untuk solusi awal model transportasi."""

from __future__ import annotations

import numpy as np

from .utils import TOL, TransportationResult, build_initial_result


def solve_nwc(
    cost: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
) -> TransportationResult:
    """Menyelesaikan solusi awal transportasi menggunakan Northwest Corner Method (NWC)."""
    cost_arr = np.asarray(cost, dtype=float)
    sup = np.asarray(supply, dtype=float).copy()
    dem = np.asarray(demand, dtype=float).copy()

    m, n = cost_arr.shape
    allocation = np.zeros((m, n), dtype=float)
    basis: list[tuple[int, int]] = []

    i = 0
    j = 0

    while i < m and j < n:
        jumlah = float(min(sup[i], dem[j]))
        if jumlah <= TOL:
            jumlah = 0.0
        allocation[i, j] = jumlah
        basis.append((i, j))

        sup[i] -= jumlah
        dem[j] -= jumlah

        sup_empty = sup[i] <= TOL
        dem_empty = dem[j] <= TOL

        if sup_empty and dem_empty:
            if i == m - 1 and j == n - 1:
                break
            if i < m - 1 and (j == n - 1 or sup[i + 1] > TOL or last_dir != "row"):
                i += 1
                last_dir = "row"
            else:
                j += 1
                last_dir = "col"
        elif sup_empty:
            i += 1
            last_dir = "row"
        else:
            j += 1
            last_dir = "col"

    return build_initial_result(
        method_name="NWC",
        allocation=allocation,
        cost=cost_arr,
        supply=supply,
        demand=demand,
        suppliers=suppliers,
        destinations=destinations,
        basis=basis,
    )
