"""Utilitas umum untuk validasi, perhitungan biaya, dan pemformatan hasil transportasi."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

TOL: float = 1e-8


@dataclass
class TransportationResult:
    """Menyimpan hasil perhitungan metode solusi awal transportasi."""

    method_name: str
    allocation: np.ndarray
    total_cost: float
    basis: list[tuple[int, int]]
    allocation_df: pd.DataFrame
    shipping_details_df: pd.DataFrame
    num_shipments: int
    supply_validation_df: pd.DataFrame
    demand_validation_df: pd.DataFrame
    is_feasible: bool


def calculate_total_cost(cost: np.ndarray, allocation: np.ndarray) -> float:
    """Menghitung total biaya transportasi Z = sum(c_ij * x_ij)."""
    return float(np.sum(np.asarray(cost, dtype=float) * np.asarray(allocation, dtype=float)))


def format_allocation_df(
    allocation: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
) -> pd.DataFrame:
    """Mengonversi matriks alokasi NumPy menjadi DataFrame berlabel."""
    clean_alloc = np.where(np.abs(allocation) <= TOL, 0.0, allocation)
    return pd.DataFrame(clean_alloc, index=suppliers, columns=destinations)


def build_shipping_details(
    allocation: np.ndarray,
    cost: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
    tol: float = TOL,
) -> pd.DataFrame:
    """Membentuk tabel rincian pengiriman untuk sel dengan alokasi > 0."""
    rows: list[dict[str, object]] = []
    m, n = allocation.shape
    for i in range(m):
        for j in range(n):
            qty = float(allocation[i, j])
            if qty > tol:
                unit_cost = float(cost[i, j])
                rows.append(
                    {
                        "Pemasok": suppliers[i],
                        "Tujuan": destinations[j],
                        "Jumlah Unit": qty,
                        "Biaya per Unit": unit_cost,
                        "Total Biaya": qty * unit_cost,
                    }
                )
    columns = ["Pemasok", "Tujuan", "Jumlah Unit", "Biaya per Unit", "Total Biaya"]
    return pd.DataFrame(rows, columns=columns)


def validate_allocation(
    allocation: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
    tol: float = 1e-6,
) -> tuple[bool, pd.DataFrame, pd.DataFrame]:
    """Memvalidasi kelayakan matriks alokasi terhadap kendala supply, demand, dan non-negativitas."""
    alloc = np.asarray(allocation, dtype=float)
    row_sums = alloc.sum(axis=1)
    col_sums = alloc.sum(axis=0)

    supply_diff = supply - row_sums
    demand_diff = demand - col_sums

    supply_ok = np.abs(supply_diff) <= tol
    demand_ok = np.abs(demand_diff) <= tol
    non_negative = bool(np.all(alloc >= -tol))

    supply_df = pd.DataFrame(
        {
            "Pemasok": suppliers,
            "Supply": supply,
            "Total Alokasi": row_sums,
            "Selisih": np.where(np.abs(supply_diff) <= tol, 0.0, supply_diff),
            "Status": ["Sesuai" if ok else "Tidak Sesuai" for ok in supply_ok],
        }
    )

    demand_df = pd.DataFrame(
        {
            "Tujuan": destinations,
            "Demand": demand,
            "Total Alokasi": col_sums,
            "Selisih": np.where(np.abs(demand_diff) <= tol, 0.0, demand_diff),
            "Status": ["Sesuai" if ok else "Tidak Sesuai" for ok in demand_ok],
        }
    )

    is_feasible = bool(non_negative and np.all(supply_ok) and np.all(demand_ok))
    return is_feasible, supply_df, demand_df


def build_initial_result(
    method_name: str,
    allocation: np.ndarray,
    cost: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
    basis: list[tuple[int, int]] | None = None,
) -> TransportationResult:
    """Membungkus matriks alokasi awal beserta seluruh metrik dan tabel validasinya."""
    clean_alloc = np.where(np.abs(allocation) <= TOL, 0.0, np.asarray(allocation, dtype=float))
    if basis is None:
        m, n = clean_alloc.shape
        basis = [(i, j) for i in range(m) for j in range(n) if clean_alloc[i, j] > TOL]

    total_cost = calculate_total_cost(cost, clean_alloc)
    allocation_df = format_allocation_df(clean_alloc, suppliers, destinations)
    shipping_details_df = build_shipping_details(clean_alloc, cost, suppliers, destinations)
    is_feasible, supply_df, demand_df = validate_allocation(
        clean_alloc, supply, demand, suppliers, destinations
    )
    num_shipments = int(np.sum(clean_alloc > TOL))

    return TransportationResult(
        method_name=method_name,
        allocation=clean_alloc,
        total_cost=total_cost,
        basis=basis,
        allocation_df=allocation_df,
        shipping_details_df=shipping_details_df,
        num_shipments=num_shipments,
        supply_validation_df=supply_df,
        demand_validation_df=demand_df,
        is_feasible=is_feasible,
    )
