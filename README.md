# Aplikasi Streamlit Optimasi Biaya Transportasi

Aplikasi interaktif berbasis **Streamlit** untuk menyelesaikan dan menganalisis model transportasi dari beberapa pemasok (supplier) ke beberapa tujuan (destination) menggunakan:

1. **Northwest Corner Method (NWC)** — solusi awal berbasis sudut kiri atas.
2. **Least Cost Method (LCM)** — solusi awal berbasis biaya unit terkecil.
3. **Vogel's Approximation Method (VAM)** — solusi awal berbasis penalti selisih dua biaya terkecil.
4. **Modified Distribution Method (MODI)** — pengujian optimalitas dan optimasi iteratif hingga mencapai kriteria optimalitas ($\Delta_{ij} \ge 0$).

## Struktur Proyek

```text
├── app.py                              # Aplikasi utama Streamlit (7 halaman)
├── streamlit.py                        # Entrypoint alternatif menuju app.py
├── requirements.txt                    # Dependensi Python
├── README.md                           # Dokumentasi proyek
├── tabel_biaya_transportasi            # Dataset contoh
├── algorithms/
│   ├── __init__.py
│   ├── data_loader.py                  # Pembacaan dan validasi CSV
│   ├── utils.py                        # Utilitas biaya, validasi, dan rincian pengiriman
│   ├── nwc.py                          # Northwest Corner Method
│   ├── lcm.py                          # Least Cost Method
│   ├── vam.py                          # Vogel's Approximation Method
│   └── modi.py                         # Modified Distribution Method (MODI)

```

## Format File CSV

- Kolom pertama berisi nama pemasok (baris terakhir berisi label `Demand`).
- Kolom tengah berisi nama tujuan distribusi.
- Kolom terakhir berisi kapasitas `Supply` per pemasok.
- Baris terakhir berisi kebutuhan `Demand` per tujuan (sel kanan bawah dapat berisi total atau kosong).

## Cara Menjalankan Aplikasi

Dari direktori `Proyek UAS` (atau `antigraviti`):

```bash
# Menggunakan virtual environment proyek
..\.venv\Scripts\streamlit.exe run app.py
```

Atau dari dalam folder proyek ini:

```bash
pip install -r requirements.txt
streamlit run app.py
```
