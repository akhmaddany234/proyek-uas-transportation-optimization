from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .utils import TOL, TransportationResult, build_initial_result


def iterasi_nwc(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> Iterator[dict]:
    """Menjalankan NWC langkah demi langkah. Data asli tidak diubah."""
    cost_arr = np.asarray(cost, dtype=float)
    sup = np.asarray(supply, dtype=float).copy()
    dem = np.asarray(demand, dtype=float).copy()

    m, n = cost_arr.shape
    allocation = np.zeros((m, n), dtype=float)
    akumulasi = 0.0
    last_dir = "row"

    i = 0
    j = 0
    iterasi = 1

    while i < m and j < n:
        jumlah = float(min(sup[i], dem[j]))
        if jumlah <= TOL:
            jumlah = 0.0
        allocation[i, j] = jumlah
        biaya_langkah = jumlah * cost_arr[i, j]
        akumulasi += biaya_langkah

        sup[i] -= jumlah
        dem[j] -= jumlah

        yield {
            "iterasi": iterasi,
            "baris": i,
            "kolom": j,
            "alokasi": jumlah,
            "biaya_satuan": float(cost_arr[i, j]),
            "biaya_langkah": float(biaya_langkah),
            "akumulasi": float(akumulasi),
            "matriks": allocation.copy(),
            "sisa_supply": float(sup[i]),
            "sisa_demand": float(dem[j]),
        }
        iterasi += 1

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


def solve_nwc(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray,
              suppliers: list[str], destinations: list[str]) -> TransportationResult:
    cost_arr = np.asarray(cost, dtype=float)
    allocation = np.zeros(cost_arr.shape, dtype=float)
    basis: list[tuple[int, int]] = []

    for langkah in iterasi_nwc(cost_arr, supply, demand):
        allocation = langkah["matriks"]
        basis.append((langkah["baris"], langkah["kolom"]))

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