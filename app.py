from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from algorithms import (MODIResult,TransportationData,TransportationResult,parse_and_validate_csv,
                        solve_lcm,solve_modi,solve_nwc,solve_vam,)
from algorithms.lcm import iterasi_lcm
from algorithms.modi import MODIIterationRecord
from algorithms.nwc import iterasi_nwc
from algorithms.vam import iterasi_vam

DEFAULT_CSV_PATH = BASE_DIR / "tabel_biaya_transportasi.csv"

PAGES = ["Dashboard","Data Transportasi","Solusi Awal", "Proses Solusi Awal", "Perbandingan Solusi Awal","Optimasi MODI","Proses MODI","Analisis Konvergensi"]

METHOD_SOLVERS = {
    "NWC": ("Northwest Corner Method (NWC)", solve_nwc),
    "LCM": ("Least Cost Method (LCM)", solve_lcm),
    "VAM": ("Vogel's Approximation Method (VAM)", solve_vam),
}


def format_idr(value: float):
    formatted = f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"Rp {formatted}"


def format_num(value: float):
    if np.isclose(value, round(value), atol=1e-6):
        return f"{int(round(value)):,}".replace(",", ".")
    return f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _clear_computation_state():
    st.session_state["initial_results"] = {}
    st.session_state["modi_results"] = {}


def _load_dataset(file_or_path: Any, source_name: str):
    """Membaca, memvalidasi, dan menyimpan dataset ke session_state."""
    data, errors, raw_preview = parse_and_validate_csv(file_or_path, source_name=source_name)
    st.session_state["raw_preview"] = raw_preview
    st.session_state["active_source_name"] = source_name
    _clear_computation_state()

    if errors or data is None:
        st.session_state["data"] = None
        st.session_state["validation_errors"] = errors
        return False

    st.session_state["data"] = data
    st.session_state["validation_errors"] = []
    return True


def _init_session_state():
    if "initialized" not in st.session_state:
        st.session_state["initialized"] = True
        st.session_state["data"] = None
        st.session_state["validation_errors"] = []
        st.session_state["raw_preview"] = None
        st.session_state["active_source_name"] = None
        st.session_state["initial_results"] = {}
        st.session_state["modi_results"] = {}
        st.session_state["last_uploaded_sig"] = None
        st.session_state["uploader_key"] = 0

        if DEFAULT_CSV_PATH.exists():
            _load_dataset(DEFAULT_CSV_PATH, DEFAULT_CSV_PATH.name)


def _apply_custom_styles():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #475569;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem;
            color: #0f172a;
        }
        .section-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }
        .badge-ok {
            display: inline-block;
            background-color: #dcfce7;
            color: #166534;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .badge-warn {
            display: inline-block;
            background-color: #fef3c7;
            color: #92400e;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .badge-err {
            display: inline-block;
            background-color: #fee2e2;
            color: #991b1b;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _require_valid_data() -> TransportationData | None:
    data: TransportationData | None = st.session_state.get("data")
    errors: list[str] = st.session_state.get("validation_errors", [])
    if data is None:
        st.error(
            "Data transportasi yang valid belum tersedia. Silakan buka halaman **Data Transportasi** "
            "untuk mengunggah CSV yang valid atau memuat ulang dataset bawaan."
        )
        if errors:
            with st.expander("Lihat detail kesalahan validasi data"):
                for err in errors:
                    st.write(f"- {err}")
        return None
    return data


def _compute_initial_method(data: TransportationData, method_code: str) -> TransportationResult:
    """Menjalankan dan menyimpan hasil metode solusi awal ke session_state."""
    _, solver_fn = METHOD_SOLVERS[method_code]
    res = solver_fn(
        data.cost,
        data.supply,
        data.demand,
        data.suppliers,
        data.destinations,
    )
    st.session_state["initial_results"][method_code] = res
    return res


def _compute_modi_method(data: TransportationData,method_code: str,max_iterations: int = 1000,tol: float = 1e-7,) -> MODIResult:
    """Menjalankan optimasi MODI berdasarkan metode solusi awal yang dipilih."""
    init_results: dict[str, TransportationResult] = st.session_state["initial_results"]
    if method_code not in init_results:
        _compute_initial_method(data, method_code)
    init_res = init_results[method_code]

    modi_res = solve_modi(
        cost=data.cost,
        initial_allocation=init_res.allocation,
        supply=data.supply,
        demand=data.demand,
        suppliers=data.suppliers,
        destinations=data.destinations,
        initial_method=method_code,
        initial_basis=init_res.basis,
        max_iterations=max_iterations,
        tol=tol,
    )
    st.session_state["modi_results"][method_code] = modi_res
    return modi_res


def _build_comparison_df(init_results: dict[str, TransportationResult]) -> pd.DataFrame:
    """Membentuk DataFrame perbandingan biaya antar-metode solusi awal."""
    rows: list[dict[str, object]] = []
    available = [(code, init_results[code]) for code in ("NWC", "LCM", "VAM") if code in init_results]
    if not available:
        return pd.DataFrame()

    best_cost = min(res.total_cost for _, res in available)
    for code, res in available:
        diff = res.total_cost - best_cost
        pct = (diff / best_cost * 100.0) if best_cost > 0 else 0.0
        rows.append(
            {
                "Metode": code,
                "Nama Metode": METHOD_SOLVERS[code][0],
                "Total Biaya": res.total_cost,
                "Jumlah Pengiriman": res.num_shipments,
                "Selisih vs Terbaik": diff,
                "Perbedaan (%)": pct,
            }
        )
    return pd.DataFrame(rows)


def _render_allocation_matrix(df: pd.DataFrame) -> None:
    """Menampilkan matriks alokasi dengan sorotan warna untuk sel bernilai positif."""
    styled = df.style.format("{:,.2f}").apply(
        lambda col: [
            "background-color: #dcfce7; font-weight: 600; color: #14532d;" if v > 1e-8 else "color: #94a3b8;"
            for v in col
        ]
    )
    st.dataframe(styled, use_container_width=True)


# ==============================================================================
# HALAMAN 1 — DASHBOARD
# ==============================================================================
def render_dashboard():
    st.title("Dashboard Optimasi Biaya Transportasi")

    data = _require_valid_data()
    if data is None:
        return

    init_results: dict[str, TransportationResult] = st.session_state.get("initial_results", {})
    modi_results: dict[str, MODIResult] = st.session_state.get("modi_results", {})

    st.subheader("Ringkasan Permasalahan Transportasi")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Jumlah Pemasok", f"{data.cost.shape[0]}")
    col2.metric("Jumlah Tujuan", f"{data.cost.shape[1]}")
    col3.metric("Total Supply", f"{format_num(data.total_supply)} unit")
    col4.metric("Total Demand", f"{format_num(data.total_demand)} unit")
    col5.metric(
        "Status Model",
        "Seimbang" if data.is_balanced else "Tidak Seimbang",
        delta="Supply = Demand" if data.is_balanced else "Perlu Penyeimbangan",
    )

    st.subheader("Ringkasan Total Biaya Transportasi")
    if not init_results and not modi_results:
        st.info(
            "Belum ada metode optimasi yang dijalankan pada dataset ini. "
            "Buka halaman **Solusi Awal** atau **Optimasi MODI** untuk menghitung total biaya."
        )
    else:
        metric_cols = st.columns(4)
        for idx, code in enumerate(("NWC", "LCM", "VAM")):
            if code in init_results:
                metric_cols[idx].metric(
                    f"Biaya Awal {code}",
                    format_idr(init_results[code].total_cost),
                    delta=f"{init_results[code].num_shipments} rute aktif",
                )
            else:
                metric_cols[idx].metric(f"Biaya Awal {code}", "Belum dihitung")

        if modi_results:
            best_modi = min(modi_results.values(), key=lambda r: r.final_cost)
            metric_cols[3].metric(
                f"Biaya MODI ({best_modi.initial_method})",
                format_idr(best_modi.final_cost),
                delta=f"Hemat {best_modi.savings_pct:.2f}%"
                if best_modi.savings >= 0
                else f"Naik {abs(best_modi.savings_pct):.2f}%",
            )
        else:
            metric_cols[3].metric("Biaya MODI", "Belum dihitung")

    st.subheader("Distribusi Supply dan Demand")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        fig_sup = px.bar(
            data.supply_df,
            x="Pemasok",
            y="Supply",
            title="Distribusi Kapasitas Supply per Pemasok",
            text_auto=",.0f",
            color_discrete_sequence=["#2563eb"],
        )
        fig_sup.update_layout(
            xaxis_title="Pemasok",
            yaxis_title="Jumlah Unit",
            margin=dict(t=45, b=20, l=10, r=10),
            height=370,
        )
        st.plotly_chart(fig_sup, use_container_width=True)

    with chart_right:
        fig_dem = px.bar(
            data.demand_df,
            x="Tujuan",
            y="Demand",
            title="Distribusi Kebutuhan Demand per Tujuan",
            text_auto=",.0f",
            color_discrete_sequence=["#0d9488"],
        )
        fig_dem.update_layout(
            xaxis_title="Tujuan",
            yaxis_title="Jumlah Unit",
            margin=dict(t=45, b=20, l=10, r=10),
            height=370,
        )
        st.plotly_chart(fig_dem, use_container_width=True)

    st.subheader("Metodologi")
    st.markdown(
        """
        1. **Northwest Corner Method (NWC)** — solusi awal berbasis posisi sudut kiri atas.
        2. **Least Cost Method (LCM)** — solusi awal berbasis prioritas biaya unit terkecil.
        3. **Vogel's Approximation Method (VAM)** — solusi awal berbasis selisih penalti biaya baris/kolom.
        4. **Modified Distribution Method (MODI)** — pengujian optimalitas dan perbaikan iteratif melalui nilai potensial $R_i + Kj = C_ij$ dan indeks perbaikan $\\Delta_{ij} = C_ij - R_i - K_j$.
        """
    )


# ==============================================================================
# HALAMAN 2 — DATA TRANSPORTASI
# ==============================================================================
def render_data_page() -> None:
    st.title("Data Transportasi")

    with st.expander("Format Struktur CSV yang Didukung", expanded=False):
        st.markdown(
            """
            - **Kolom pertama**: nama pemasok (baris terakhir berisi label `Demand`).
            - **Kolom tengah**: nama tujuan distribusi.
            - **Kolom terakhir**: kapasitas `Supply` masing-masing pemasok.
            - **Baris terakhir**: kebutuhan `Demand` masing-masing tujuan (sel kanan bawah dapat berisi total atau kosong karena tidak dipakai dalam perhitungan).
            """
        )
        example_df = pd.DataFrame(
            {
                "Pemasok": ["Supplier 1", "Supplier 2", "Demand"],
                "Tujuan 1": [100, 120, 300],
                "Tujuan 2": [150, 130, 600],
                "Supply": [500.0, 400.0, np.nan],
            }
        )
        st.dataframe(example_df, use_container_width=True, hide_index=True)

    up_col, btn_col = st.columns([3, 1])
    with up_col:
        uploaded_file = st.file_uploader(
            "Unggah File CSV Biaya Transportasi",
            type=["csv"],
            key=f"csv_uploader_{st.session_state.get('uploader_key', 0)}",
            help="File CSV harus memiliki baris Demand di akhir dan kolom Supply di kolom terakhir.",
        )
    with btn_col:
        st.write("")
        st.write("")
        if DEFAULT_CSV_PATH.exists():
            if st.button("Gunakan Dataset Bawaan", use_container_width=True):
                st.session_state["last_uploaded_sig"] = None
                st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
                _load_dataset(DEFAULT_CSV_PATH, DEFAULT_CSV_PATH.name)
                st.rerun()

    if uploaded_file is not None:
        sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("last_uploaded_sig") != sig:
            st.session_state["last_uploaded_sig"] = sig
            _load_dataset(uploaded_file, uploaded_file.name)

    errors: list[str] = st.session_state.get("validation_errors", [])
    raw_preview: pd.DataFrame | None = st.session_state.get("raw_preview")
    data: TransportationData | None = st.session_state.get("data")

    if errors:
        st.error("Validasi Data Gagal — Perhitungan Tidak Dapat Dilanjutkan:")
        for err in errors:
            st.markdown(f"- {err}")
        if raw_preview is not None:
            st.subheader("Pratinjau Data yang Diunggah")
            st.dataframe(raw_preview, use_container_width=True)
        return

    if data is None:
        st.info("Silakan unggah file CSV atau muat dataset bawaan untuk memulai.")
        return

    st.success(
        f"Data **{data.source_name}** valid dan seimbang "
        f"({data.cost.shape[0]} pemasok × {data.cost.shape[1]} tujuan)."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Supply", f"{format_num(data.total_supply)} unit")
    m2.metric("Total Demand", f"{format_num(data.total_demand)} unit")
    m3.metric("Keseimbangan", "Seimbang (Supply = Demand)")

    tab_raw, tab_cost, tab_sup, tab_dem = st.tabs(
        [
            "Tabel Data Asli",
            "Matriks Biaya Transportasi",
            "Tabel Supply",
            "Tabel Demand",
        ]
    )

    with tab_raw:
        st.dataframe(data.raw_df, use_container_width=True)

    with tab_cost:
        st.dataframe(data.cost_df.style.format("{:,.2f}"), use_container_width=True)

    with tab_sup:
        sup_view = data.supply_df.copy()
        st.dataframe(
            sup_view.style.format({"Supply": "{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.write(f"**Total Supply:** {format_num(data.total_supply)} unit")

    with tab_dem:
        dem_view = data.demand_df.copy()
        st.dataframe(
            dem_view.style.format({"Demand": "{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.write(f"**Total Demand:** {format_num(data.total_demand)} unit")


# ==============================================================================
# HALAMAN 3 — SOLUSI AWAL
# ==============================================================================
def _render_initial_method_tab(data: TransportationData, code: str) -> None:
    label, _ = METHOD_SOLVERS[code]
    init_results: dict[str, TransportationResult] = st.session_state["initial_results"]

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.subheader(label)
    with top_right:
        if st.button(f"Jalankan {code}", key=f"btn_run_{code}", type="primary", use_container_width=True):
            _compute_initial_method(data, code)

    if code not in init_results:
        st.info(f"Klik tombol **Jalankan {code}** untuk menghitung solusi awal.")
        return

    res = init_results[code]

    st.markdown("#### Ringkasan Hasil")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Biaya Transportasi", format_idr(res.total_cost))
    c2.metric("Jumlah Pengiriman Aktif", f"{res.num_shipments} rute")
    c3.metric("Jumlah Sel Basis Awal", f"{len(res.basis)}")
    c4.metric("Validasi Kendala", "Valid (Feasible)" if res.is_feasible else "Tidak Valid")

    st.markdown("#### A. Matriks Alokasi")
    _render_allocation_matrix(res.allocation_df)

    st.markdown("#### B. Detail Pengiriman")
    detail_fmt = res.shipping_details_df.style.format(
        {
            "Jumlah Unit": "{:,.2f}",
            "Biaya per Unit": "{:,.2f}",
            "Total Biaya": "{:,.2f}",
        }
    )
    st.dataframe(detail_fmt, use_container_width=True, hide_index=True)



def render_initial_solutions_page() -> None:
    st.title("Solusi Awal Transportasi")


    data = _require_valid_data()
    if data is None:
        return

    tabs = st.tabs(
        [
            "1. Northwest Corner Method (NWC)",
            "2. Least Cost Method (LCM)",
            "3. Vogel's Approximation Method (VAM)",
        ]
    )
    for tab, code in zip(tabs, ("NWC", "LCM", "VAM")):
        with tab:
            _render_initial_method_tab(data, code)


# ==============================================================================
# HALAMAN 4 — PERBANDINGAN SOLUSI AWAL
# ==============================================================================
def render_comparison_page() -> None:
    st.title("Perbandingan Solusi Awal")

    data = _require_valid_data()
    if data is None:
        return

    init_results: dict[str, TransportationResult] = st.session_state["initial_results"]
    missing = [code for code in ("NWC", "LCM", "VAM") if code not in init_results]

    if missing:
        st.warning(f"Metode berikut belum dihitung: {', '.join(missing)}.")
        if st.button("Hitung Semua Metode untuk Perbandingan Lengkap", type="primary"):
            for code in ("NWC", "LCM", "VAM"):
                _compute_initial_method(data, code)
            st.rerun()

    if len(init_results) < 2:
        st.info("Minimal dua metode perlu dihitung untuk menampilkan perbandingan.")
        return

    comp_df = _build_comparison_df(init_results)
    min_cost = comp_df["Total Biaya"].min()
    max_cost = comp_df["Total Biaya"].max()
    best_methods = comp_df.loc[
        np.isclose(comp_df["Total Biaya"], min_cost, rtol=0.0, atol=1e-6), "Metode"
    ].tolist()

    m1, m2, m3 = st.columns(3)
    m1.metric("Metode Biaya Terendah", ", ".join(best_methods), delta=format_idr(min_cost))
    m2.metric("Biaya Tertinggi", format_idr(max_cost))
    spread = max_cost - min_cost
    spread_pct = (spread / max_cost * 100.0) if max_cost > 0 else 0.0
    m3.metric("Rentang Selisih Biaya", format_idr(spread), delta=f"{spread_pct:.2f}% dari tertinggi")

    st.subheader("Tabel Perbandingan Biaya Awal")
    display_df = comp_df[["Metode", "Total Biaya", "Jumlah Pengiriman", "Selisih vs Terbaik", "Perbedaan (%)"]].copy()
    st.dataframe(
        display_df.style.format(
            {
                "Total Biaya": "{:,.2f}",
                "Selisih vs Terbaik": "{:,.2f}",
                "Perbedaan (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Grafik Perbandingan Total Biaya")
    colors = [
        "#16a34a" if np.isclose(val, min_cost, rtol=0.0, atol=1e-6) else "#3b82f6"
        for val in comp_df["Total Biaya"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=comp_df["Metode"],
                y=comp_df["Total Biaya"],
                marker_color=colors,
                text=[format_idr(v) for v in comp_df["Total Biaya"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Perbandingan Total Biaya Solusi Awal",
        xaxis_title="Metode",
        yaxis_title="Total Biaya Transportasi",
        yaxis=dict(range=[0, max_cost * 1.15]),
        height=420,
        margin=dict(t=55, b=25, l=20, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matriks Selisih Biaya Antar-Metode")
    methods = comp_df["Metode"].tolist()
    costs = comp_df.set_index("Metode")["Total Biaya"].to_dict()
    diff_matrix = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for r in methods:
        for c in methods:
            diff_matrix.loc[r, c] = costs[r] - costs[c]
    st.caption("Nilai sel menunjukkan (Biaya Metode Baris − Biaya Metode Kolom).")
    st.dataframe(diff_matrix.style.format("{:,.2f}"), use_container_width=True)


# ==============================================================================
# HALAMAN 5 — OPTIMASI MODI
# ==============================================================================
def render_modi_page():
    st.title("Optimasi Modified Distribution Method (MODI)")

    data = _require_valid_data()
    if data is None:
        return

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        selected_method = st.selectbox(
            "Pilih Metode Solusi Awal",
            options=["NWC", "LCM", "VAM"],
            format_func=lambda c: f"{c} — {METHOD_SOLVERS[c][0]}",
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        run_clicked = st.button("Jalankan Optimasi MODI", type="primary", use_container_width=True)

    with st.expander("Pengaturan Lanjutan Algoritma MODI", expanded=False):
        max_iter = st.number_input("Batas Maksimum Iterasi", min_value=10, max_value=5000, value=1000, step=50)
        tol_exp = st.selectbox("Toleransi Numerik Optimalitas", options=[0, 1e-7, 1e-6, 1e-9], index=0)

    if run_clicked:
        with st.spinner(f"Menjalankan optimasi MODI dari solusi awal {selected_method}..."):
            _compute_modi_method(
                data,
                selected_method,
                max_iterations=int(max_iter),
                tol=float(tol_exp),
            )

    modi_results: dict[str, MODIResult] = st.session_state["modi_results"]
    if selected_method not in modi_results:
        st.info(
            f"Pilih solusi awal lalu klik **Jalankan Optimasi MODI** untuk memulai optimasi dari {selected_method}."
        )
        return

    res = modi_results[selected_method]
    expected_basis_size = data.cost.shape[0] + data.cost.shape[1] - 1

    if res.is_optimal:
        st.markdown(
            f'<span class="badge-ok">Status Optimalitas: {res.status}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="badge-err">Status Optimalitas: {res.status}</span>',
            unsafe_allow_html=True,
        )

    st.write("")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Biaya Awal", format_idr(res.initial_cost))
    m2.metric("Biaya Akhir MODI", format_idr(res.final_cost))
    m3.metric("Penghematan Biaya", format_idr(res.savings))
    m4.metric("Persentase Penghematan", f"{res.savings_pct:.2f}%")
    m5.metric("Jumlah Iterasi", f"{res.iterations_count}")

    deg_steps = sum(1 for rec in res.history if rec.is_degenerate_step)
    # st.caption(
    #     f"Ukuran basis MODI: **{len(res.final_basis)}** sel (m + n − 1 = {expected_basis_size}) | "
    #     f"Sel basis nol ditambahkan pada inisialisasi: **{res.degenerate_initial_cells_added}** | "
    #     f"Iterasi degenerasi (θ = 0): **{deg_steps}** | "
    #     f"Kelayakan kendala: **{'Sesuai' if res.is_feasible else 'Tidak Sesuai'}**"
    # )

    st.subheader("Riwayat Iterasi MODI")
    if res.history_df.empty:
        st.success(
            "Solusi awal sudah memenuhi kriteria optimalitas (seluruh indeks perbaikan Δij ≥ 0) "
            "pada iterasi ke-0 tanpa memerlukan pivot."
        )
    else:
        st.dataframe(
            res.history_df.style.format(
                {
                    "Indeks Perbaikan (Δ)": "{:,.2f}",
                    "Theta (θ)": "{:,.2f}",
                    "Biaya Sebelum": "{:,.2f}",
                    "Biaya Setelah": "{:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    tab_alloc, tab_detail, tab_uv, tab_val = st.tabs(
        [
            "Matriks Alokasi Akhir",
            "Detail Pengiriman Optimal",
            "Potensial (R_i, K_j) & Indeks Perbaikan Akhir",
            "Validasi Supply & Demand",
        ]
    )

    with tab_alloc:
        _render_allocation_matrix(res.allocation_df)

    with tab_detail:
        st.dataframe(
            res.shipping_details_df.style.format(
                {
                    "Jumlah Unit": "{:,.2f}",
                    "Biaya per Unit": "{:,.2f}",
                    "Total Biaya": "{:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_uv:
        uv_col1, uv_col2 = st.columns(2)
        with uv_col1:
            u_df = pd.DataFrame({"Pemasok": data.suppliers, "Nilai R_i": res.final_u})
            st.dataframe(u_df.style.format({"Nilai R_i": "{:,.2f}"}), use_container_width=True, hide_index=True)
        with uv_col2:
            v_df = pd.DataFrame({"Tujuan": data.destinations, "Nilai K_j": res.final_v})
            st.dataframe(v_df.style.format({"Nilai K_j": "{:,.2f}"}), use_container_width=True, hide_index=True)

        st.caption("Matriks Indeks Perbaikan Akhir Δ_ij = C_ij − R_i - Kj (0 pada sel basis):")
        delta_df = pd.DataFrame(res.final_delta_matrix, index=data.suppliers, columns=data.destinations)
        st.dataframe(delta_df.style.format("{:,.2f}"), use_container_width=True)

    with tab_val:
        vc1, vc2 = st.columns(2)
        with vc1:
            st.dataframe(
                res.supply_validation_df.style.format(
                    {"Supply": "{:,.2f}", "Total Alokasi": "{:,.2f}", "Selisih": "{:,.2f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        with vc2:
            st.dataframe(
                res.demand_validation_df.style.format(
                    {"Demand": "{:,.2f}", "Total Alokasi": "{:,.2f}", "Selisih": "{:,.2f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )


# ==============================================================================
# HALAMAN 6 — ANALISIS KONVERGENSI
# ==============================================================================
def render_convergence_page() -> None:
    st.title("Analisis Konvergensi MODI")

    data = _require_valid_data()
    if data is None:
        return

    modi_results: dict[str, MODIResult] = st.session_state["modi_results"]
    if not modi_results:
        st.info("Belum ada hasil optimasi MODI yang tersedia.")
        quick_method = st.selectbox("Pilih metode awal untuk dioptimasi:", ["NWC", "LCM", "VAM"])
        if st.button("Jalankan Optimasi MODI Sekarang", type="primary"):
            _compute_modi_method(data, quick_method)
            st.rerun()
        return

    available_methods = list(modi_results.keys())
    selected_method = st.selectbox(
        "Pilih Hasil Optimasi MODI yang Dianalisis",
        options=available_methods,
        format_func=lambda c: f"{c} — {METHOD_SOLVERS[c][0]}",
    )
    res = modi_results[selected_method]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Iterasi MODI", f"{res.iterations_count}")
    c2.metric("Biaya Awal", format_idr(res.initial_cost))
    c3.metric("Biaya Akhir", format_idr(res.final_cost))
    c4.metric("Total Penghematan", format_idr(res.savings))
    c5.metric("Penurunan Biaya", f"{res.savings_pct:.2f}%")

    conv_df = res.convergence_df.copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=conv_df["Iterasi"],
            y=conv_df["Total Biaya"],
            mode="lines+markers",
            name=f"MODI ({selected_method})",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=8),
            customdata=conv_df["Indeks Perbaikan Minimum"],
            hovertemplate=(
                "Iterasi: %{x}<br>"
                "Total Biaya: Rp %{y:,.2f}<br>"
                "Δ Minimum: %{customdata:,.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Grafik Konvergensi Total Biaya MODI (Solusi Awal: {selected_method})",
        xaxis_title="Iterasi",
        yaxis_title="Total Biaya Transportasi",
        xaxis=dict(dtick=1 if res.iterations_count <= 25 else None),
        height=430,
        margin=dict(t=55, b=25, l=20, r=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Interpretasi otomatis berbasis hasil aktual
    st.subheader("Interpretasi Otomatis Hasil Konvergensi")
    deg_steps = sum(1 for rec in res.history if rec.is_degenerate_step)
    if res.iterations_count == 0:
        if res.is_optimal:
            st.success(
                f"Solusi awal **{selected_method}** sebesar **{format_idr(res.initial_cost)}** telah memenuhi "
                "kriteria optimalitas pada iterasi ke-0 (seluruh Δij ≥ 0), sehingga tidak diperlukan iterasi perbaikan."
            )
        else:
            st.warning(
                f"Algoritma berhenti pada iterasi ke-0 dengan status **{res.status}** tanpa mencapai kondisi optimal."
            )
    else:
        if res.savings > 1e-6:
            trend_msg = (
                f"Biaya transportasi mengalami **penurunan** sebesar **{format_idr(res.savings)}** "
                f"(**{res.savings_pct:.2f}%**), dari **{format_idr(res.initial_cost)}** "
                f"menjadi **{format_idr(res.final_cost)}** dalam **{res.iterations_count} iterasi**."
            )
        elif res.savings < -1e-6:
            trend_msg = (
                f"Biaya transportasi tercatat **meningkat** sebesar **{format_idr(abs(res.savings))}** "
                f"dalam **{res.iterations_count} iterasi**."
            )
        else:
            trend_msg = (
                f"Total biaya tetap pada **{format_idr(res.final_cost)}** setelah **{res.iterations_count} iterasi** "
                "(terjadi pergeseran basis degenerasi tanpa perubahan nilai fungsi tujuan)."
            )

        deg_note = (
            f" Selama proses optimasi terdapat **{deg_steps} iterasi degenerasi** (θ = 0) "
            "di mana basis berubah tetapi total biaya sementara tidak turun."
            if deg_steps > 0
            else ""
        )

        if res.is_optimal:
            opt_note = (
                " Pada akhir iterasi, seluruh sel non-basis memiliki indeks perbaikan Δij ≥ 0 "
                "sehingga solusi **telah mencapai kondisi optimal**."
            )
            st.success(trend_msg + deg_note + opt_note)
        else:
            opt_note = (
                f" Namun, algoritma berhenti dengan status **{res.status}**, sehingga solusi **belum dapat dinyatakan optimal**."
            )
            st.warning(trend_msg + deg_note + opt_note)

    if len(modi_results) > 1:
        st.subheader("Perbandingan Kurva Konvergensi Antar-Solusi Awal")
        fig_multi = go.Figure()
        palette = {"NWC": "#2563eb", "LCM": "#dc2626", "VAM": "#16a34a"}
        for code, mres in modi_results.items():
            fig_multi.add_trace(
                go.Scatter(
                    x=mres.convergence_df["Iterasi"],
                    y=mres.convergence_df["Total Biaya"],
                    mode="lines+markers",
                    name=f"{code} ({mres.iterations_count} iter)",
                    line=dict(color=palette.get(code, "#64748b"), width=2.5),
                )
            )
        fig_multi.update_layout(
            xaxis_title="Iterasi",
            yaxis_title="Total Biaya Transportasi",
            height=400,
            margin=dict(t=30, b=25, l=20, r=20),
        )
        st.plotly_chart(fig_multi, use_container_width=True)


def _render_iterasi_vam(data: TransportationData, langkah: dict) -> None:
    """Menampilkan satu iterasi VAM dengan susunan bagian A-D seperti di notebook."""
    i, j = langkah["baris"], langkah["kolom"]
    jenis = langkah["jenis"]

    st.markdown(f"## Iterasi {langkah['iterasi']} - VAM Modifikasi")

    st.markdown("### A. Matriks Alokasi Sementara")
    tabel = pd.DataFrame(langkah["matriks"], index=data.suppliers, columns=data.destinations)
    _render_allocation_matrix(tabel)

    for huruf, sumbu, label, indeks in (("B", "baris", data.suppliers, i), ("C", "kolom", data.destinations, j)):
        st.markdown(f"### {huruf}. Perhitungan Penalti {sumbu.title()}")
        penalti = langkah[f"penalti_{sumbu}"]
        tabel_penalti = pd.DataFrame(
            {"Penalti": [penalti[k] for k in sorted(penalti)]},
            index=[label[k] for k in sorted(penalti)],
        )
        st.dataframe(tabel_penalti.style.format("{:,.2f}"), use_container_width=True)

        terpilih = jenis == sumbu
        st.write(f"{sumbu.title()} dengan Penalti Terbesar: **{label[indeks] if terpilih else '-'}**")
        st.write(f"Nilai Penalti {sumbu.title()}: **{format_num(langkah['penalti']) if terpilih else 0}**")

    st.markdown("### D. Hasil Pemilihan Sel dan Alokasi")
    st.markdown(
        f"""
| Keterangan | Nilai |
|---|---|
| Sel Terpilih (Baris, Kolom) | ({data.suppliers[i]}, {data.destinations[j]}) |
| Cost pada Sel Terpilih | {format_idr(langkah['biaya_satuan'])} |
| Jumlah Alokasi | {format_num(langkah['alokasi'])} |
| Biaya Langkah | {format_idr(langkah['biaya_langkah'])} |
| Akumulasi Biaya (Z) | {format_idr(langkah['akumulasi'])} |
"""
    )
    st.divider()


def _render_iterasi(data: TransportationData, langkah: dict) -> None:
    """Menampilkan satu iterasi: matriks alokasi utuh dan ringkasan sel yang diisi."""
    i, j = langkah["baris"], langkah["kolom"]
    pemasok, tujuan = data.suppliers[i], data.destinations[j]

    st.markdown(f"#### Iterasi {langkah['iterasi']}")
    tabel = pd.DataFrame(langkah["matriks"], index=data.suppliers, columns=data.destinations)

    def sorot(df: pd.DataFrame) -> pd.DataFrame:
        gaya = pd.DataFrame("", index=df.index, columns=df.columns)
        gaya.iloc[i, j] = "background-color: #fde68a; font-weight: 700; color: #78350f;"
        return gaya

    st.dataframe(tabel.style.format("{:,.2f}").apply(sorot, axis=None), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sel yang Diisi", f"{pemasok} → {tujuan}")
    c2.metric("Alokasi", f"{format_num(langkah['alokasi'])} unit")
    c3.metric("Biaya Langkah", format_idr(langkah["biaya_langkah"]))
    c4.metric("Akumulasi Biaya (Z)", format_idr(langkah["akumulasi"]))
    st.caption(
        f"Biaya per unit: {format_idr(langkah['biaya_satuan'])} | "
        f"Sisa supply {pemasok}: {format_num(langkah['sisa_supply'])} | "
        f"Sisa demand {tujuan}: {format_num(langkah['sisa_demand'])}"
    )


def _render_proses_tab(data: TransportationData, code: str, solver) -> None:
    st.subheader(METHOD_SOLVERS[code][0])
    riwayat = list(solver(data.cost, data.supply, data.demand))
    if not riwayat:
        st.info("Tidak ada data untuk dihitung.")
        return

    tampilkan = _render_iterasi_vam if code == "VAM" else _render_iterasi

    m1, m2 = st.columns(2)
    m1.metric("Jumlah Iterasi", f"{len(riwayat)}")
    m2.metric("Total Biaya Awal (Z)", format_idr(riwayat[-1]["akumulasi"]))

    if st.toggle("Tampilkan semua iterasi sekaligus", key=f"{code}_semua"):
        for langkah in riwayat:
            tampilkan(data, langkah)
    else:
        nomor = 1
        if len(riwayat) > 1:
            nomor = st.slider("Pilih iterasi", 1, len(riwayat), 1, key=f"{code}_iterasi")
        tampilkan(data, riwayat[nomor - 1])

    st.subheader("Ringkasan Iterasi")
    ringkasan = pd.DataFrame(
        [
            {
                "Iterasi": x["iterasi"],
                "Sel": f"{data.suppliers[x['baris']]} → {data.destinations[x['kolom']]}",
                "Alokasi": x["alokasi"],
                "Biaya Langkah (Rp)": x["biaya_langkah"],
                "Akumulasi Z (Rp)": x["akumulasi"],
            }
            for x in riwayat
        ]
    )
    st.dataframe(
        ringkasan.style.format(
            {"Alokasi": "{:,.2f}", "Biaya Langkah (Rp)": "{:,.2f}", "Akumulasi Z (Rp)": "{:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_proses_perhitungan_page() -> None:
    st.title("Proses Solusi Awal")

    data = _require_valid_data()
    if data is None:
        return

    solvers = {"NWC": iterasi_nwc, "LCM": iterasi_lcm, "VAM": iterasi_vam}
    tabs = st.tabs([METHOD_SOLVERS[code][0] for code in solvers])
    for tab, (code, solver) in zip(tabs, solvers.items()):
        with tab:
            _render_proses_tab(data, code, solver)


# ==============================================================================
# HALAMAN — PROSES MODI (PER ITERASI)
# ==============================================================================
def _tabel_dengan_sorotan(df: pd.DataFrame, sorotan: dict[tuple[int, int], str], fmt: str = "{:,.2f}"):
    """DataFrame berformat dengan warna latar pada sel tertentu: {(baris, kolom): css}."""

    def gaya(d: pd.DataFrame) -> pd.DataFrame:
        hasil = pd.DataFrame("", index=d.index, columns=d.columns)
        for (r, c), css in sorotan.items():
            hasil.iloc[r, c] = css
        return hasil

    return df.style.format(fmt).apply(gaya, axis=None)


def _render_iterasi_modi(data: TransportationData, rec: MODIIterationRecord) -> None:
    sup, dst = data.suppliers, data.destinations
    i_in, j_in = rec.entering_cell
    i_out, j_out = rec.leaving_cell
    basis = set(rec.basis_before or [])

    st.markdown(f"## Iterasi {rec.iteration} - MODI")

    st.markdown("### A. Matriks Alokasi Sebelum Iterasi")
    st.caption("Sel hijau = sel basis (terisi). Sel kuning = sel masuk.")
    sebelum = pd.DataFrame(rec.allocation_before, index=sup, columns=dst)
    sorot = {(i, j): "background-color: #dcfce7; color: #14532d;" for i, j in basis}
    sorot[(i_in, j_in)] = "background-color: #fde68a; font-weight: 700; color: #78350f;"
    st.dataframe(_tabel_dengan_sorotan(sebelum, sorot), use_container_width=True)

    st.markdown("### B. Nilai Potensial (R_i dan K_j)")
    st.caption("Dihitung dari sel basis dengan R_i + K_j = C_ij, dengan R pertama = 0.")
    kiri, kanan = st.columns(2)
    kiri.dataframe(
        pd.DataFrame({"Pemasok": sup, "Nilai R_i": rec.u}).style.format({"Nilai R_i": "{:,.2f}"}),
        use_container_width=True, hide_index=True,
    )
    kanan.dataframe(
        pd.DataFrame({"Tujuan": dst, "Nilai K_j": rec.v}).style.format({"Nilai K_j": "{:,.2f}"}),
        use_container_width=True, hide_index=True,
    )

    st.markdown("### C. Matriks Indeks Perbaikan (Δ_ij = C_ij − R_i − K_j)")
    st.caption("Sel basis bernilai 0. Merah = Δ negatif (berpotensi menurunkan biaya). Kuning = Δ paling negatif (sel masuk).")
    delta = pd.DataFrame(rec.delta_matrix, index=sup, columns=dst)
    sorot = {
        (i, j): "background-color: #fee2e2; color: #991b1b;"
        for i in range(delta.shape[0]) for j in range(delta.shape[1])
        if (i, j) not in basis and rec.delta_matrix[i, j] < -1e-7
    }
    sorot[(i_in, j_in)] = "background-color: #fde68a; font-weight: 700; color: #78350f;"
    st.dataframe(_tabel_dengan_sorotan(delta, sorot), use_container_width=True)

    st.markdown("### D. Sel Masuk, Siklus Tertutup, dan Sel Keluar")
    st.markdown(
        f"""
| Keterangan | Nilai |
|---|---|
| Sel Masuk | ({sup[i_in]}, {dst[j_in]}) |
| Indeks Perbaikan (Δ) | {format_num(rec.improvement_index)} |
| Siklus Tertutup | {rec.cycle_str} |
| Theta (θ) | {format_num(rec.theta)} |
| Sel Keluar | ({sup[i_out]}, {dst[j_out]}) |
| Langkah Degenerasi | {"Ya (θ = 0)" if rec.is_degenerate_step else "Tidak"} |
"""
    )

    st.markdown("### E. Matriks Alokasi Setelah Iterasi")
    sesudah = pd.DataFrame(rec.allocation_after, index=sup, columns=dst)
    sorot = {(i_in, j_in): "background-color: #fde68a; font-weight: 700; color: #78350f;"}
    st.dataframe(_tabel_dengan_sorotan(sesudah, sorot), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Biaya Sebelum", format_idr(rec.total_cost_before))
    c2.metric("Biaya Setelah", format_idr(rec.total_cost_after))
    c3.metric("Penurunan", format_idr(rec.total_cost_before - rec.total_cost_after))
    st.divider()


def _render_pemeriksaan_akhir_modi(data: TransportationData, res: MODIResult) -> None:
    st.markdown("## Pemeriksaan Optimalitas Akhir")
    kiri, kanan = st.columns(2)
    kiri.dataframe(
        pd.DataFrame({"Pemasok": data.suppliers, "Nilai R_i": res.final_u}).style.format({"Nilai R_i": "{:,.2f}"}),
        use_container_width=True, hide_index=True,
    )
    kanan.dataframe(
        pd.DataFrame({"Tujuan": data.destinations, "Nilai K_j": res.final_v}).style.format({"Nilai K_j": "{:,.2f}"}),
        use_container_width=True, hide_index=True,
    )
    delta = pd.DataFrame(res.final_delta_matrix, index=data.suppliers, columns=data.destinations)
    st.dataframe(delta.style.format("{:,.2f}"), use_container_width=True)
    if res.is_optimal:
        st.success("Seluruh Δij ≥ 0, sehingga solusi sudah **optimal**.")
    else:
        st.warning(f"Status: **{res.status}**.")
    st.markdown("#### Matriks Alokasi Akhir")
    _render_allocation_matrix(res.allocation_df)
    st.metric("Total Biaya Akhir (Z)", format_idr(res.final_cost))


def render_proses_modi_page() -> None:
    st.title("Proses Optimasi MODI per Iterasi")

    data = _require_valid_data()
    if data is None:
        return

    kiri, kanan = st.columns([2, 1])
    with kiri:
        metode = st.selectbox(
            "Pilih Metode Solusi Awal",
            options=["NWC", "LCM", "VAM"],
            format_func=lambda c: f"{c} — {METHOD_SOLVERS[c][0]}",
            key="proses_modi_metode",
        )
    with kanan:
        st.write("")
        st.write("")
        jalankan = st.button("Jalankan MODI", type="primary", use_container_width=True, key="proses_modi_run")

    if jalankan:
        with st.spinner(f"Menjalankan MODI dari solusi awal {metode}..."):
            _compute_modi_method(data, metode)

    res: MODIResult | None = st.session_state["modi_results"].get(metode)
    if res is None:
        st.info(f"Klik **Jalankan MODI** untuk melihat proses optimasi dari solusi awal {metode}.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Iterasi", f"{res.iterations_count}")
    c2.metric("Biaya Awal", format_idr(res.initial_cost))
    c3.metric("Biaya Akhir", format_idr(res.final_cost))

    if not res.history:
        st.success("Solusi awal sudah optimal pada iterasi ke-0, tidak ada iterasi perbaikan.")
        _render_pemeriksaan_akhir_modi(data, res)
        return

    semua = st.toggle("Tampilkan semua iterasi sekaligus", key=f"modi_semua_{metode}")
    if semua:
        for rec in res.history:
            _render_iterasi_modi(data, rec)
    else:
        nomor = 1
        if len(res.history) > 1:
            nomor = st.slider("Pilih iterasi", 1, len(res.history), 1, key=f"modi_iter_{metode}")
        _render_iterasi_modi(data, res.history[nomor - 1])

    if semua or nomor == len(res.history):
        _render_pemeriksaan_akhir_modi(data, res)
    else:
        st.caption("Geser slider ke iterasi terakhir untuk melihat pemeriksaan optimalitas akhir.")


def main():
    st.set_page_config(
        page_title="Optimasi Biaya Transportasi",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_custom_styles()
    _init_session_state()

    with st.sidebar:
        st.title("Optimasi Transportasi")
        st.caption("NWC • LCM • VAM • MODI")
        page = st.radio("Navigasi Halaman", options=PAGES, index=0)

        st.divider()
        data: TransportationData | None = st.session_state.get("data")
        src_name: str | None = st.session_state.get("active_source_name")
        if data is not None:
            st.success(f"Dataset aktif: **{src_name}**")
        else:
            st.warning("Belum ada dataset valid yang aktif.")

        if DEFAULT_CSV_PATH.exists():
            if st.button("Muat Dataset Bawaan", use_container_width=True):
                st.session_state["last_uploaded_sig"] = None
                st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
                _load_dataset(DEFAULT_CSV_PATH, DEFAULT_CSV_PATH.name)
                st.rerun()

    if page == "Dashboard":
        render_dashboard()
    elif page == "Data Transportasi":
        render_data_page()
    elif page == "Solusi Awal":
        render_initial_solutions_page()
    elif page == "Proses Solusi Awal":
        render_proses_perhitungan_page()    
    elif page == "Perbandingan Solusi Awal":
        render_comparison_page()
    elif page == "Optimasi MODI":
        render_modi_page()
    elif page == "Proses MODI":
        render_proses_modi_page()
    elif page == "Analisis Konvergensi":
        render_convergence_page()



if __name__ == "__main__":
    main()