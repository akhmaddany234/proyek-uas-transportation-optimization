from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .utils import TOL, TransportationResult, build_initial_result


def iterasi_lcm(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> Iterator[dict]:
    """Menjalankan LCM langkah demi langkah. Data asli tidak diubah."""
    cost_arr = np.asarray(cost, dtype=float)
    sup_LC = np.asarray(supply, dtype=float).copy()
    dem_LC = np.asarray(demand, dtype=float).copy()

    m, n = cost_arr.shape
    allocation = np.zeros((m, n), dtype=float)
    akumulasi = 0.0
    iterasi = 1

    baris_aktif = set(range(m))
    kolom_aktif = set(range(n))

    while baris_aktif and kolom_aktif:
        biaya_min = min(cost_arr[i, j] for i in baris_aktif for j in kolom_aktif)

        kandidat = [
            (i, j)
            for i in sorted(baris_aktif)
            for j in sorted(kolom_aktif)
            if np.isclose(cost_arr[i, j], biaya_min, rtol=0.0, atol=TOL)
        ]

        i, j = kandidat[0]

        jumlah = float(min(sup_LC[i], dem_LC[j]))
        if jumlah <= TOL:
            jumlah = 0.0

        allocation[i, j] = jumlah
        biaya_langkah = jumlah * cost_arr[i, j]
        akumulasi += biaya_langkah

        sup_LC[i] -= jumlah
        dem_LC[j] -= jumlah

        if sup_LC[i] <= TOL:
            baris_aktif.remove(i)
        if dem_LC[j] <= TOL:
            kolom_aktif.remove(j)

        yield {
            "iterasi": iterasi,
            "baris": i,
            "kolom": j,
            "alokasi": jumlah,
            "biaya_satuan": float(cost_arr[i, j]),
            "biaya_langkah": float(biaya_langkah),
            "akumulasi": float(akumulasi),
            "matriks": allocation.copy(),
            "sisa_supply": float(sup_LC[i]),
            "sisa_demand": float(dem_LC[j]),
        }
        iterasi += 1


def solve_lcm(cost: np.ndarray,supply: np.ndarray,demand: np.ndarray,suppliers: list[str],destinations: list[str],) -> TransportationResult:
    """Menyelesaikan solusi awal transportasi menggunakan Least Cost Method (LCM)."""
    cost_arr = np.asarray(cost, dtype=float)
    allocation = np.zeros(cost_arr.shape, dtype=float)
    basis: list[tuple[int, int]] = []

    for langkah in iterasi_lcm(cost_arr, supply, demand):
        allocation = langkah["matriks"]
        basis.append((langkah["baris"], langkah["kolom"]))

    return build_initial_result(
        method_name="LCM",
        allocation=allocation,
        cost=cost_arr,
        supply=supply,
        demand=demand,
        suppliers=suppliers,
        destinations=destinations,
        basis=basis,
    )