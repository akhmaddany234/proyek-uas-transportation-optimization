# Aplikasi Streamlit Optimasi Biaya Transportasi

Aplikasi interaktif berbasis **Streamlit** untuk menyelesaikan dan menganalisis model transportasi dari beberapa pemasok (supplier) ke beberapa tujuan (destination) menggunakan:

1. **Northwest Corner Method (NWC)** — solusi awal berbasis sudut kiri atas.
2. **Least Cost Method (LCM)** — solusi awal berbasis biaya unit terkecil.
3. **Vogel's Approximation Method (VAM)** — solusi awal berbasis penalti selisih dua biaya terkecil.
4. **Modified Distribution Method (MODI)** — pengujian optimalitas dan optimasi iteratif hingga mencapai kriteria optimalitas ($\Delta_{ij} \ge 0$).

Proyek ini disusun untuk memenuhi Ujian Akhir Semester (UAS) mata kuliah **Teknik Optimasi**, Program Studi S1 Sains Data, Universitas Negeri Surabaya (UNESA).

## Latar Belakang

Distribusi barang dari beberapa pemasok ke banyak lokasi tujuan melibatkan persediaan, permintaan, dan biaya transportasi yang berbeda-beda. Tanpa perencanaan yang baik, biaya pengiriman menjadi tinggi. Proyek ini memodelkan masalah tersebut sebagai **Masalah Transportasi** (pemrograman linear) dan membandingkan kualitas tiga metode solusi awal sebelum diuji optimalitasnya dengan MODI.

Studi kasus: distribusi **peralatan media informasi** dari **8 supplier** ke **21 kota tujuan** di Indonesia dengan total **87.310 unit** (supply = demand, model seimbang).

## Tujuan

- Memformulasikan masalah distribusi ke dalam model transportasi (variabel keputusan, fungsi objektif, kendala).
- Mengimplementasikan NWC, LCM, dan VAM sebagai solusi awal menggunakan Python.
- Menerapkan MODI untuk menguji dan memperoleh solusi optimal.
- Membandingkan hasil ketiga metode berdasarkan total biaya dan jumlah iterasi.

## Formulasi Matematis

**Indeks:** $i = 1,\dots,m$ (supplier), $j = 1,\dots,n$ (kota tujuan).

**Parameter:** $a_i$ = kapasitas supplier $i$, $b_j$ = permintaan kota $j$, $c_{ij}$ = biaya per unit dari $i$ ke $j$ (rupiah/unit).

**Variabel keputusan:** $x_{ij} \ge 0$ = jumlah unit yang dikirim dari supplier $i$ ke kota $j$.

$$\min Z = \sum_{i=1}^{m}\sum_{j=1}^{n} c_{ij}\,x_{ij}$$

dengan kendala:

$$\sum_{j=1}^{n} x_{ij} = a_i,\quad i=1,\dots,m \qquad\qquad \sum_{i=1}^{m} x_{ij} = b_j,\quad j=1,\dots,n$$

**Dual (dasar uji MODI):**

$$\max W = \sum_i a_i u_i + \sum_j b_j v_j \quad \text{dengan } u_i + v_j \le c_{ij}$$

## Ringkasan Metode

| Metode | Prinsip | Catatan implementasi |
|---|---|---|
| NWC | Alokasi mulai sel kiri-atas, bergerak ke kanan/bawah sesuai sisa supply-demand; biaya tidak dipakai | Pada kasus degenerat, sel bernilai nol tetap dicatat sebagai basis agar jumlah basis tepat $m+n-1$ |
| LCM | Alokasi ke sel berbiaya terkecil lebih dulu (greedy) | Seluruh sel diurutkan sekali menurut $c_{ij}$ (seri: baris, lalu kolom) |
| VAM | Hitung penalti (selisih biaya terkecil dan terkecil kedua) tiap baris/kolom, alokasikan ke garis berpenalti terbesar | Bila supply dan demand habis bersamaan, hanya satu garis dicoret agar basis tetap $m+n-1$ |
| MODI | Hitung $u_i, v_j$ dari sel basis, lalu biaya reduksi $\Delta_{ij}=c_{ij}-u_i-v_j$; sel dengan $\Delta_{ij}<0$ paling negatif masuk basis | Basis dilengkapi sel nol berbiaya terendah tanpa membentuk siklus (union-find); iterasi berhenti saat semua $\Delta_{ij}\ge 0$ |

## Hasil Utama

| Metode | Biaya Awal | Iterasi MODI | Biaya Akhir (Optimal) | Penghematan |
|---|---|---|---|---|
| NWC | Rp2.788.226.250,00 | 31 | Rp2.707.472.687,50 | Rp80.753.562,50 (2,90%) |
| LCM | Rp2.856.800.575,00 | 35 | Rp2.707.472.687,50 | Rp149.327.887,50 (5,23%) |
| VAM | Rp2.711.303.087,50 | 4 | Rp2.707.472.687,50 | Rp3.830.400,00 (0,14%) |

**Kesimpulan singkat:**

- Ketiga metode konvergen ke **biaya optimal yang sama**, yaitu **Rp2.707.472.687,50**.
- **VAM** menghasilkan solusi awal terbaik dan paling cepat mencapai optimal (hanya 4 iterasi).
- Penghematan terbesar pada LCM terjadi karena solusi awalnya paling mahal, bukan karena metodenya lebih unggul.
- Pada kasus ini, kualitas solusi awal memengaruhi jumlah iterasi, tetapi tidak memengaruhi biaya optimal akhir.

## Struktur Proyek

```text
├── app.py                              # Aplikasi utama Streamlit (7 halaman)
├── streamlit.py                        # Entrypoint alternatif menuju app.py
├── requirements.txt                    # Dependensi Python
├── README.md                           # Dokumentasi proyek
├── tabel_biaya_transportasi            # Dataset contoh
├── notebook/
│   ├── NWC,LC,VAM.ipynb                # Perhitungan Metode NWC,LC,VAM dengan optimasi modi
│   ├── tabel_biaya_transportasi.csv    # Data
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
- Total supply harus sama dengan total demand (model seimbang).

Contoh struktur (disederhanakan):

| Supplier | 1 | 2 | ... | 21 | Supply |
|---|---|---|---|---|---|
| A | c<sub>A1</sub> | c<sub>A2</sub> | ... | c<sub>A21</sub> | a<sub>A</sub> |
| ... | ... | ... | ... | ... | ... |
| Demand | b<sub>1</sub> | b<sub>2</sub> | ... | b<sub>21</sub> | total |

## Cara Menjalankan Aplikasi

Dari direktori `Proyek UAS`:

```bash
# Menggunakan virtual environment proyek
..\.venv\Scripts\streamlit.exe run app.py
```

Atau dari dalam folder proyek ini:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Penulis

| Nama | NIM |
|---|---|
| Ani Rosidah | 23031554046 |
| Shofwa Aulia Muryidah | 23031554081 |
| Akhmad Dany | 23031554234 |

**Dosen Pengampu:** Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D.