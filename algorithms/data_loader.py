"""Pembacaan dan validasi data tabel biaya transportasi berformat CSV."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TransportationData:
    """Representasi data model transportasi yang sudah tervalidasi."""

    raw_df: pd.DataFrame
    cost: np.ndarray
    supply: np.ndarray
    demand: np.ndarray
    suppliers: list[str]
    destinations: list[str]
    cost_df: pd.DataFrame
    supply_df: pd.DataFrame
    demand_df: pd.DataFrame
    total_supply: float
    total_demand: float
    is_balanced: bool
    source_name: str


def _read_csv_flexible(file_or_path: Any) -> pd.DataFrame:
    """Membaca CSV dari path, bytes, string buffer, atau UploadedFile Streamlit."""
    if isinstance(file_or_path, (str, Path)):
        return pd.read_csv(file_or_path, encoding="utf-8-sig")

    if hasattr(file_or_path, "seek"):
        file_or_path.seek(0)

    if isinstance(file_or_path, (bytes, bytearray)):
        return pd.read_csv(BytesIO(file_or_path), encoding="utf-8-sig")

    if isinstance(file_or_path, StringIO):
        return pd.read_csv(file_or_path)

    return pd.read_csv(file_or_path, encoding="utf-8-sig")


def _convert_numeric_block(df_block: pd.DataFrame, block_name: str) -> tuple[np.ndarray | None, list[str]]:
    """Mengonversi blok DataFrame menjadi array float dan melaporkan sel yang tidak valid."""
    errors: list[str] = []
    numeric_df = pd.DataFrame(index=df_block.index, columns=df_block.columns, dtype=float)

    for r_idx, row_label in enumerate(df_block.index):
        for c_idx, col_label in enumerate(df_block.columns):
            val = df_block.iloc[r_idx, c_idx]
            if pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
                errors.append(
                    f"{block_name} pada baris '{row_label}', kolom '{col_label}' kosong (NaN)."
                )
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                errors.append(
                    f"{block_name} pada baris '{row_label}', kolom '{col_label}' "
                    f"bernilai '{val}' (harus numerik)."
                )
                continue
            if not np.isfinite(num):
                errors.append(
                    f"{block_name} pada baris '{row_label}', kolom '{col_label}' tidak hingga."
                )
                continue
            if num < 0:
                errors.append(
                    f"{block_name} pada baris '{row_label}', kolom '{col_label}' "
                    f"bernilai negatif ({num}). Nilai tidak boleh negatif."
                )
                continue
            numeric_df.iloc[r_idx, c_idx] = num

    if errors:
        return None, errors
    return numeric_df.to_numpy(dtype=float), []


def _convert_numeric_series(series: pd.Series, series_name: str) -> tuple[np.ndarray | None, list[str]]:
    """Mengonversi Series menjadi array float 1D dan memeriksa nilai non-negatif."""
    errors: list[str] = []
    values: list[float] = []

    for label, val in series.items():
        if pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
            errors.append(f"{series_name} pada '{label}' kosong (NaN).")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"{series_name} pada '{label}' bernilai '{val}' (harus numerik).")
            continue
        if not np.isfinite(num):
            errors.append(f"{series_name} pada '{label}' tidak hingga.")
            continue
        if num < 0:
            errors.append(
                f"{series_name} pada '{label}' bernilai negatif ({num}). Nilai tidak boleh negatif."
            )
            continue
        values.append(num)

    if errors:
        return None, errors
    return np.array(values, dtype=float), []


def parse_and_validate_csv(
    file_or_path: Any,
    source_name: str = "dataset.csv",
    balance_tol: float = 1e-6,
) -> tuple[TransportationData | None, list[str], pd.DataFrame | None]:
    """
    Membaca dan memvalidasi CSV transportasi sesuai format:
    - Kolom pertama: nama pemasok (baris terakhir: baris Demand).
    - Kolom tengah: nama tujuan.
    - Kolom terakhir: Supply (sel kanan bawah diabaikan).
    Mengembalikan (data_valid, daftar_error, raw_df_preview).
    """
    try:
        raw_df = _read_csv_flexible(file_or_path)
    except Exception as exc:
        return None, [f"Gagal membaca file CSV: {exc}"], None

    if raw_df.empty:
        return None, ["File CSV kosong dan tidak memiliki data."], raw_df

    raw_df = raw_df.copy()
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    if raw_df.shape[0] < 2:
        return (
            None,
            [
                "Dimensi baris tidak mencukupi. File harus memiliki minimal 1 baris pemasok "
                "dan 1 baris Demand di bagian akhir."
            ],
            raw_df,
        )

    if raw_df.shape[1] < 3:
        return (
            None,
            [
                "Dimensi kolom tidak mencukupi. File harus memiliki minimal kolom pemasok, "
                "1 kolom tujuan, dan 1 kolom Supply di bagian akhir."
            ],
            raw_df,
        )

    errors: list[str] = []

    raw_suppliers = raw_df.iloc[:-1, 0].tolist()
    suppliers: list[str] = []
    for idx, name in enumerate(raw_suppliers):
        if pd.isna(name) or str(name).strip() == "":
            errors.append(f"Nama pemasok pada baris data ke-{idx + 1} kosong.")
            suppliers.append(f"Pemasok_{idx + 1}")
        else:
            suppliers.append(str(name).strip())

    if len(set(suppliers)) != len(suppliers):
        errors.append("Terdapat nama pemasok duplikat. Setiap pemasok harus memiliki nama unik.")

    raw_destinations = list(raw_df.columns[1:-1])
    destinations: list[str] = []
    for idx, col in enumerate(raw_destinations):
        if str(col).strip() == "" or str(col).startswith("Unnamed:"):
            errors.append(f"Nama kolom tujuan ke-{idx + 1} kosong atau tidak valid.")
            destinations.append(f"Tujuan_{idx + 1}")
        else:
            destinations.append(str(col).strip())

    if len(set(destinations)) != len(destinations):
        errors.append("Terdapat nama kolom tujuan duplikat. Setiap tujuan harus memiliki nama unik.")

    cost_block = raw_df.iloc[:-1, 1:-1].copy()
    cost_block.index = suppliers
    cost_block.columns = destinations

    supply_series = raw_df.iloc[:-1, -1].copy()
    supply_series.index = suppliers

    demand_series = raw_df.iloc[-1, 1:-1].copy()
    demand_series.index = destinations

    cost_arr, cost_errors = _convert_numeric_block(cost_block, "Biaya transportasi")
    supply_arr, supply_errors = _convert_numeric_series(supply_series, "Supply")
    demand_arr, demand_errors = _convert_numeric_series(demand_series, "Demand")

    errors.extend(cost_errors)
    errors.extend(supply_errors)
    errors.extend(demand_errors)

    if errors or cost_arr is None or supply_arr is None or demand_arr is None:
        return None, errors, raw_df

    m, n = cost_arr.shape
    if m != len(supply_arr) or n != len(demand_arr):
        return (
            None,
            [
                f"Dimensi matriks biaya ({m}x{n}) tidak sesuai dengan panjang supply "
                f"({len(supply_arr)}) dan demand ({len(demand_arr)})."
            ],
            raw_df,
        )

    total_supply = float(np.sum(supply_arr))
    total_demand = float(np.sum(demand_arr))

    if total_supply <= 0 or total_demand <= 0:
        return (
            None,
            [
                "Total supply dan total demand harus lebih besar dari 0 untuk membentuk model distribusi."
            ],
            raw_df,
        )

    diff = abs(total_supply - total_demand)
    is_balanced = bool(diff <= balance_tol)
    if not is_balanced:
        return (
            None,
            [
                f"Model transportasi tidak seimbang! Total Supply ({total_supply:,.2f}) "
                f"tidak sama dengan Total Demand ({total_demand:,.2f}), "
                f"selisih = {diff:,.2f} unit. Perhitungan tidak dapat dilanjutkan."
            ],
            raw_df,
        )

    cost_df = pd.DataFrame(cost_arr, index=suppliers, columns=destinations)
    supply_df = pd.DataFrame({"Pemasok": suppliers, "Supply": supply_arr})
    demand_df = pd.DataFrame({"Tujuan": destinations, "Demand": demand_arr})

    data = TransportationData(
        raw_df=raw_df,
        cost=cost_arr,
        supply=supply_arr,
        demand=demand_arr,
        suppliers=suppliers,
        destinations=destinations,
        cost_df=cost_df,
        supply_df=supply_df,
        demand_df=demand_df,
        total_supply=total_supply,
        total_demand=total_demand,
        is_balanced=True,
        source_name=source_name,
    )
    return data, [], raw_df


def load_transportation_csv(file_or_path: Any, source_name: str = "dataset.csv") -> TransportationData:
    """Versi strict yang melempar ValueError jika CSV tidak valid atau tidak seimbang."""
    data, errors, _ = parse_and_validate_csv(file_or_path, source_name=source_name)
    if errors or data is None:
        raise ValueError("\n".join(errors))
    return data
