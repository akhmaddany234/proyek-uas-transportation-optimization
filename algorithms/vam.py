"""Implementasi Vogel's Approximation Method (VAM) untuk solusi awal model transportasi."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .utils import TOL, TransportationResult, build_initial_result


def iterasi_vam(cost: np.ndarray, supply: np.ndarray, demand: np.ndarray) -> Iterator[dict]:
    """Menjalankan VAM langkah demi langkah. Data asli tidak diubah."""
    cost_arr = np.asarray(cost, dtype=float)
    sup = np.asarray(supply, dtype=float).copy()
    dem = np.asarray(demand, dtype=float).copy()

    m, n = cost_arr.shape
    allocation = np.zeros((m, n), dtype=float)
    akumulasi = 0.0
    iterasi = 1

    baris_aktif = set(range(m))
    kolom_aktif = set(range(n))

    while baris_aktif and kolom_aktif:
        penalties: list[tuple[float, float, int, int, str]] = []

        for i in sorted(baris_aktif):
            row_costs = sorted(float(cost_arr[i, j]) for j in kolom_aktif)
            penalty = (row_costs[1] - row_costs[0]) if len(row_costs) >= 2 else row_costs[0]
            penalties.append((penalty, row_costs[0], 0, i, "baris"))

        for j in sorted(kolom_aktif):
            col_costs = sorted(float(cost_arr[i, j]) for i in baris_aktif)
            penalty = (col_costs[1] - col_costs[0]) if len(col_costs) >= 2 else col_costs[0]
            penalties.append((penalty, col_costs[0], 1, j, "kolom"))

        # Prioritaskan penalti terbesar; tie-breaker: biaya minimum terkecil, baris sebelum kolom, indeks terkecil
        penalties.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        _, biaya_min, _, indeks, jenis = penalties[0]

        if jenis == "baris":
            i = indeks
            tie_cols = [
                j
                for j in sorted(kolom_aktif)
                if np.isclose(cost_arr[i, j], biaya_min, rtol=0.0, atol=TOL)
            ]
            j = max(tie_cols, key=lambda col: (min(sup[i], dem[col]), -col))
        else:
            j = indeks
            tie_rows = [
                i for i in sorted(baris_aktif)
                if np.isclose(cost_arr[i, j], biaya_min, rtol=0.0, atol=TOL)
            ]
            i = max(tie_rows, key=lambda row: (min(sup[row], dem[j]), -row))

        jumlah = float(min(sup[i], dem[j]))
        if jumlah <= TOL:
            jumlah = 0.0

        allocation[i, j] = jumlah
        biaya_langkah = jumlah * cost_arr[i, j]
        akumulasi += biaya_langkah

        sup[i] -= jumlah
        dem[j] -= jumlah

        if sup[i] <= TOL:
            baris_aktif.remove(i)
        if dem[j] <= TOL:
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
            "sisa_supply": float(sup[i]),
            "sisa_demand": float(dem[j]),
            "jenis": jenis,
            "penalti": penalties[0][0],
            "penalti_baris": {p[3]: p[0] for p in penalties if p[4] == "baris"},
            "penalti_kolom": {p[3]: p[0] for p in penalties if p[4] == "kolom"},
        }
        iterasi += 1


def solve_vam(cost: np.ndarray,supply: np.ndarray,demand: np.ndarray,suppliers: list[str],destinations: list[str],) -> TransportationResult:
    """Menyelesaikan solusi awal transportasi menggunakan Vogel's Approximation Method (VAM)."""
    cost_arr = np.asarray(cost, dtype=float)
    allocation = np.zeros(cost_arr.shape, dtype=float)
    basis: list[tuple[int, int]] = []

    for langkah in iterasi_vam(cost_arr, supply, demand):
        allocation = langkah["matriks"]
        basis.append((langkah["baris"], langkah["kolom"]))

    return build_initial_result(
        method_name="VAM",
        allocation=allocation,
        cost=cost_arr,
        supply=supply,
        demand=demand,
        suppliers=suppliers,
        destinations=destinations,
        basis=basis,
    )