from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .utils import (
    TOL,
    build_shipping_details,
    calculate_total_cost,
    format_allocation_df,
    validate_allocation,
)


@dataclass
class MODIIterationRecord:
    """Menyimpan detail lengkap satu iterasi optimasi MODI."""

    iteration: int
    entering_cell: tuple[int, int]
    entering_label: str
    improvement_index: float
    cycle: list[tuple[int, int]]
    cycle_str: str
    theta: float
    leaving_cell: tuple[int, int]
    leaving_label: str
    total_cost_before: float
    total_cost_after: float
    is_degenerate_step: bool
    # Data tambahan untuk menampilkan proses per iterasi (sebelum pivot dilakukan)
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    delta_matrix: np.ndarray | None = None
    basis_before: list[tuple[int, int]] | None = None
    allocation_before: np.ndarray | None = None
    allocation_after: np.ndarray | None = None


@dataclass
class MODIResult:
    """Menyimpan seluruh hasil dan riwayat konvergensi metode MODI."""

    initial_method: str
    initial_allocation: np.ndarray
    initial_cost: float
    final_allocation: np.ndarray
    final_cost: float
    savings: float
    savings_pct: float
    status: str
    is_optimal: bool
    iterations_count: int
    history: list[MODIIterationRecord]
    history_df: pd.DataFrame
    convergence_df: pd.DataFrame
    final_basis: list[tuple[int, int]]
    final_u: np.ndarray
    final_v: np.ndarray
    final_delta_matrix: np.ndarray
    degenerate_initial_cells_added: int
    allocation_df: pd.DataFrame
    shipping_details_df: pd.DataFrame
    supply_validation_df: pd.DataFrame
    demand_validation_df: pd.DataFrame
    is_feasible: bool


class _UnionFind:
    """Struktur Disjoint Set Union untuk menjaga basis sebagai spanning tree."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def build_spanning_tree_basis(
    allocation: np.ndarray,
    cost: np.ndarray,
    initial_basis: list[tuple[int, int]] | None = None,
    tol: float = TOL,
) -> tuple[list[tuple[int, int]], int]:
    """
    Membentuk basis berukuran m + n - 1 berupa spanning tree pada graf bipartit baris-kolom.
    Menangani degenerasi dengan menambahkan sel bernilai nol independen berbiaya terkecil.
    Mengembalikan (basis, jumlah_sel_degenerasi_ditambahkan).
    """
    m, n = allocation.shape
    target_size = m + n - 1
    uf = _UnionFind(m + n)
    basis: list[tuple[int, int]] = []
    basis_set: set[tuple[int, int]] = set()

    # 1. Masukkan semua sel dengan alokasi positif terlebih dahulu
    positive_cells = [
        (i, j)
        for i in range(m)
        for j in range(n)
        if allocation[i, j] > tol
    ]
    for i, j in positive_cells:
        if uf.union(i, m + j):
            basis.append((i, j))
            basis_set.add((i, j))

    # 2. Gunakan basis awal dari metode konstruksi (jika ada dan masih asiklik)
    if initial_basis:
        for i, j in initial_basis:
            if (i, j) not in basis_set and uf.union(i, m + j):
                basis.append((i, j))
                basis_set.add((i, j))

    degenerate_added = 0
    # 3. Tangani degenerasi jika jumlah sel basis < m + n - 1
    if len(basis) < target_size:
        zero_candidates = [
            (float(cost[i, j]), i, j)
            for i in range(m)
            for j in range(n)
            if (i, j) not in basis_set
        ]
        zero_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        for _, i, j in zero_candidates:
            if len(basis) == target_size:
                break
            if uf.union(i, m + j):
                basis.append((i, j))
                basis_set.add((i, j))
                if allocation[i, j] <= tol:
                    degenerate_added += 1

    if len(basis) != target_size:
        raise ValueError(
            f"Gagal membentuk basis spanning tree berukuran {target_size} "
            f"(terbentuk {len(basis)} sel basis)."
        )

    return basis, degenerate_added


def compute_potentials(cost: np.ndarray, basis: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung nilai potensial baris (u) dan kolom (v) menggunakan BFS pada spanning tree basis."""
    m, n = cost.shape
    u: list[float | None] = [None] * m
    v: list[float | None] = [None] * n

    row_adj: list[list[int]] = [[] for _ in range(m)]
    col_adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in basis:
        row_adj[i].append(j)
        col_adj[j].append(i)

    u[0] = 0.0
    queue: deque[tuple[str, int]] = deque([("r", 0)])

    while queue:
        kind, idx = queue.popleft()
        if kind == "r":
            u_val = u[idx]
            assert u_val is not None
            for j in row_adj[idx]:
                if v[j] is None:
                    v[j] = float(cost[idx, j]) - u_val
                    queue.append(("c", j))
        else:
            v_val = v[idx]
            assert v_val is not None
            for i in col_adj[idx]:
                if u[i] is None:
                    u[i] = float(cost[i, idx]) - v_val
                    queue.append(("r", i))

    if any(val is None for val in u) or any(val is None for val in v):
        raise ValueError("Basis tidak terhubung penuh sehingga potensial u dan v tidak dapat dihitung.")

    return np.array(u, dtype=float), np.array(v, dtype=float)


def compute_improvement_indices(
    cost: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    basis_set: set[tuple[int, int]],
) -> np.ndarray:
    """Menghitung matriks indeks perbaikan Δ_ij = c_ij - (u_i + v_j) untuk semua sel non-basis."""
    m, n = cost.shape
    delta = np.zeros((m, n), dtype=float)
    for i in range(m):
        for j in range(n):
            if (i, j) not in basis_set:
                delta[i, j] = float(cost[i, j]) - (float(u[i]) + float(v[j]))
    return delta


def find_closed_cycle(
    basis: list[tuple[int, int]],
    entering_cell: tuple[int, int],
    m: int,
    n: int,
) -> list[tuple[int, int]]:
    """
    Menemukan siklus tertutup unik untuk sel masuk (i_in, j_in) melalui lintasan
    pada spanning tree basis dari simpul baris R_{i_in} ke simpul kolom C_{j_in}.
    """
    i_in, j_in = entering_cell
    row_adj: list[list[int]] = [[] for _ in range(m)]
    col_adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in basis:
        row_adj[i].append(j)
        col_adj[j].append(i)

    start_node = ("r", i_in)
    target_node = ("c", j_in)

    parent: dict[tuple[str, int], tuple[str, int] | None] = {start_node: None}
    queue: deque[tuple[str, int]] = deque([start_node])

    while queue:
        node = queue.popleft()
        if node == target_node:
            break
        kind, idx = node
        neighbors = [("c", j) for j in row_adj[idx]] if kind == "r" else [("r", i) for i in col_adj[idx]]
        for nxt in neighbors:
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)

    if target_node not in parent:
        raise ValueError(f"Tidak ditemukan siklus tertutup untuk sel masuk {entering_cell}.")

    node_path: list[tuple[str, int]] = []
    cur: tuple[str, int] | None = target_node
    while cur is not None:
        node_path.append(cur)
        cur = parent[cur]
    node_path.reverse()

    # Konversi urutan simpul R -> C -> R -> ... -> C menjadi sel-sel basis pada lintasan
    tree_cells: list[tuple[int, int]] = []
    for k in range(len(node_path) - 1):
        a_kind, a_idx = node_path[k]
        _, b_idx = node_path[k + 1]
        if a_kind == "r":
            tree_cells.append((a_idx, b_idx))
        else:
            tree_cells.append((b_idx, a_idx))

    # Siklus dimulai dari sel masuk (+), diikuti sel-sel basis bergantian (-, +, -, ...)
    cycle = [entering_cell] + tree_cells
    return cycle


def _format_cycle_labels(
    cycle: list[tuple[int, int]],
    suppliers: list[str],
    destinations: list[str],
) -> str:
    """Memformat siklus tertutup beserta tanda (+) dan (-) secara bergantian."""
    parts: list[str] = []
    for idx, (r, c) in enumerate(cycle):
        sign = "+" if idx % 2 == 0 else "-"
        parts.append(f"({suppliers[r]}, {destinations[c]})[{sign}]")
    return " -> ".join(parts)


def solve_modi(
    cost: np.ndarray,
    initial_allocation: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    suppliers: list[str],
    destinations: list[str],
    initial_method: str = "NWC",
    initial_basis: list[tuple[int, int]] | None = None,
    max_iterations: int = 1000,
    tol: float = 1e-7,
) -> MODIResult:
    """Menjalankan optimasi MODI hingga optimal, terdeteksi cycling, atau batas iterasi."""
    cost_arr = np.asarray(cost, dtype=float)
    init_alloc = np.where(
        np.abs(initial_allocation) <= TOL,
        0.0,
        np.asarray(initial_allocation, dtype=float),
    )
    m, n = cost_arr.shape

    allocation = init_alloc.copy()
    initial_cost = calculate_total_cost(cost_arr, allocation)

    basis, degenerate_added = build_spanning_tree_basis(
        allocation=allocation,
        cost=cost_arr,
        initial_basis=initial_basis,
        tol=TOL,
    )
    basis_set = set(basis)
    visited_bases: set[frozenset[tuple[int, int]]] = {frozenset(basis_set)}

    history: list[MODIIterationRecord] = []
    convergence_rows: list[dict[str, object]] = [
        {
            "Iterasi": 0,
            "Total Biaya": initial_cost,
            "Indeks Perbaikan Minimum": np.nan,
        }
    ]

    status = "Optimal"
    is_optimal = False
    u = np.zeros(m, dtype=float)
    v = np.zeros(n, dtype=float)
    delta = np.zeros((m, n), dtype=float)

    for iteration in range(1, max_iterations + 1):
        u, v = compute_potentials(cost_arr, basis)
        delta = compute_improvement_indices(cost_arr, u, v, basis_set)

        non_basis_deltas = [
            (float(delta[i, j]), i, j)
            for i in range(m)
            for j in range(n)
            if (i, j) not in basis_set
        ]

        if not non_basis_deltas:
            status = "Optimal"
            is_optimal = True
            break

        # Urutkan dari indeks perbaikan paling negatif, tie-break indeks sel terkecil
        non_basis_deltas.sort(key=lambda item: (item[0], item[1], item[2]))
        min_delta = non_basis_deltas[0][0]

        if min_delta >= -tol:
            status = "Optimal"
            is_optimal = True
            break

        negative_candidates = [item for item in non_basis_deltas if item[0] < -tol]

        # Coba kandidat paling negatif terlebih dahulu; jika memicu basis berulang, fallback ke Bland's rule
        chosen_pivot: tuple[
            float,
            tuple[int, int],
            list[tuple[int, int]],
            float,
            tuple[int, int],
            set[tuple[int, int]],
        ] | None = None

        ordered_candidates = [negative_candidates[0]] + sorted(
            negative_candidates[1:], key=lambda item: (item[1], item[2])
        )

        for cand_delta, i_in, j_in in ordered_candidates:
            entering_cell = (i_in, j_in)
            cycle = find_closed_cycle(basis, entering_cell, m, n)
            negative_cells = [cycle[k] for k in range(1, len(cycle), 2)]
            theta = min(float(allocation[r, c]) for r, c in negative_cells)
            if theta <= TOL:
                theta = 0.0

            leaving_candidates = sorted(
                (r, c)
                for r, c in negative_cells
                if abs(float(allocation[r, c]) - theta) <= TOL
            )
            leaving_cell = leaving_candidates[0]
            next_basis_set = (basis_set - {leaving_cell}) | {entering_cell}

            if frozenset(next_basis_set) not in visited_bases:
                chosen_pivot = (
                    cand_delta,
                    entering_cell,
                    cycle,
                    theta,
                    leaving_cell,
                    next_basis_set,
                )
                break

        if chosen_pivot is None:
            status = "Tidak Optimal (Basis Berulang / Cycling Terdeteksi)"
            is_optimal = False
            break

        chosen_delta, entering_cell, cycle, theta, leaving_cell, next_basis_set = chosen_pivot
        cost_before = calculate_total_cost(cost_arr, allocation)
        allocation_before = allocation.copy()
        basis_before = sorted(basis_set)

        # Pembaruan alokasi sepanjang siklus tertutup dengan tanda (+, -, +, -, ...)
        for idx, (r, c) in enumerate(cycle):
            if idx % 2 == 0:
                allocation[r, c] += theta
            else:
                allocation[r, c] -= theta
            if abs(allocation[r, c]) <= TOL:
                allocation[r, c] = 0.0

        basis_set = next_basis_set
        basis = sorted(basis_set)
        visited_bases.add(frozenset(basis_set))

        cost_after = calculate_total_cost(cost_arr, allocation)
        is_deg_step = bool(theta <= TOL)

        i_in, j_in = entering_cell
        i_out, j_out = leaving_cell
        record = MODIIterationRecord(
            iteration=iteration,
            entering_cell=entering_cell,
            entering_label=f"{suppliers[i_in]} -> {destinations[j_in]}",
            improvement_index=float(chosen_delta),
            cycle=cycle,
            cycle_str=_format_cycle_labels(cycle, suppliers, destinations),
            theta=float(theta),
            leaving_cell=leaving_cell,
            leaving_label=f"{suppliers[i_out]} -> {destinations[j_out]}",
            total_cost_before=cost_before,
            total_cost_after=cost_after,
            is_degenerate_step=is_deg_step,
            u=u.copy(),
            v=v.copy(),
            delta_matrix=delta.copy(),
            basis_before=basis_before,
            allocation_before=allocation_before,
            allocation_after=allocation.copy(),
        )
        history.append(record)
        convergence_rows.append(
            {
                "Iterasi": iteration,
                "Total Biaya": cost_after,
                "Indeks Perbaikan Minimum": float(chosen_delta),
            }
        )
    else:
        # Loop mencapai max_iterations tanpa mencapai kriteria optimalitas
        u, v = compute_potentials(cost_arr, basis)
        delta = compute_improvement_indices(cost_arr, u, v, basis_set)
        non_basis_vals = [
            float(delta[i, j])
            for i in range(m)
            for j in range(n)
            if (i, j) not in basis_set
        ]
        if not non_basis_vals or min(non_basis_vals) >= -tol:
            status = "Optimal"
            is_optimal = True
        else:
            status = "Tidak Optimal (Mencapai Batas Maksimum Iterasi)"
            is_optimal = False

    final_cost = calculate_total_cost(cost_arr, allocation)
    savings = initial_cost - final_cost
    savings_pct = (savings / initial_cost * 100.0) if initial_cost > 0 else 0.0

    history_columns = [
        "Iterasi",
        "Sel Masuk",
        "Indeks Perbaikan (Δ)",
        "Siklus Tertutup",
        "Theta (θ)",
        "Sel Keluar",
        "Biaya Sebelum",
        "Biaya Setelah",
        "Langkah Degenerasi",
    ]
    history_rows = [
        {
            "Iterasi": rec.iteration,
            "Sel Masuk": rec.entering_label,
            "Indeks Perbaikan (Δ)": rec.improvement_index,
            "Siklus Tertutup": rec.cycle_str,
            "Theta (θ)": rec.theta,
            "Sel Keluar": rec.leaving_label,
            "Biaya Sebelum": rec.total_cost_before,
            "Biaya Setelah": rec.total_cost_after,
            "Langkah Degenerasi": "Ya (θ = 0)" if rec.is_degenerate_step else "Tidak",
        }
        for rec in history
    ]
    history_df = pd.DataFrame(history_rows, columns=history_columns)
    convergence_df = pd.DataFrame(convergence_rows)

    allocation_df = format_allocation_df(allocation, suppliers, destinations)
    shipping_details_df = build_shipping_details(allocation, cost_arr, suppliers, destinations)
    is_feasible, supply_df, demand_df = validate_allocation(
        allocation, supply, demand, suppliers, destinations
    )

    return MODIResult(
        initial_method=initial_method,
        initial_allocation=init_alloc,
        initial_cost=initial_cost,
        final_allocation=allocation,
        final_cost=final_cost,
        savings=savings,
        savings_pct=savings_pct,
        status=status,
        is_optimal=is_optimal,
        iterations_count=len(history),
        history=history,
        history_df=history_df,
        convergence_df=convergence_df,
        final_basis=basis,
        final_u=u,
        final_v=v,
        final_delta_matrix=delta,
        degenerate_initial_cells_added=degenerate_added,
        allocation_df=allocation_df,
        shipping_details_df=shipping_details_df,
        supply_validation_df=supply_df,
        demand_validation_df=demand_df,
        is_feasible=is_feasible,
    )