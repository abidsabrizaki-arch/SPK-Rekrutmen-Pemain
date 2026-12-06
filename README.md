# SPK Rekrutmen Pemain Sepak Bola

**Integrasi Random Forest dan TOPSIS untuk Prioritas Rekrutmen Pemain Sepak Bola**

## 1. Deskripsi Aplikasi

SPK Rekrutmen Pemain merupakan aplikasi Sistem Pendukung Keputusan yang dikembangkan untuk membantu menentukan prioritas rekrutmen pemain sepak bola berdasarkan kemampuan dan karakteristik masing-masing posisi.

Aplikasi ini mengintegrasikan Random Forest, Permutation Feature Importance (PFI), dan Technique for Order Preference by Similarity to Ideal Solution (TOPSIS).

## 2. Metode yang Digunakan

- **Random Forest:** Digunakan untuk membangun model berdasarkan atribut pemain dengan Overall Rating sebagai target.
- **Permutation Feature Importance (PFI):** Digunakan untuk mengukur tingkat kepentingan setiap atribut dan memperoleh bobot kriteria.
- **TOPSIS:** Digunakan untuk menghitung nilai preferensi dan menghasilkan perangkingan pemain.

## 3. Dataset

Dataset yang digunakan berasal dari EA SPORTS FC 26 dengan jumlah 499 pemain yang telah diseleksi berdasarkan Overall Rating minimal 80.

Data dikelompokkan menjadi empat posisi:

1. Goalkeeper (56 pemain)
2. Defender (140 pemain)
3. Midfielder (201 pemain)
4. Forward (102 pemain)

Setiap posisi menggunakan kriteria yang disesuaikan dengan karakteristik dan kebutuhan kemampuan pemain.

## 4. Fitur Aplikasi

1. Pemilihan posisi pemain.
2. Menampilkan dataset berdasarkan posisi.
3. Pembentukan model menggunakan Random Forest.
4. Pembobotan kriteria menggunakan Permutation Feature Importance.
5. Perhitungan perangkingan menggunakan TOPSIS.
6. Menampilkan hasil perangkingan pemain.
7. Mengunduh hasil perangkingan dalam format CSV.
8. Mengunggah dan menganalisis dataset sendiri.

## 5. Teknologi yang Digunakan

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- GitHub
- Streamlit Community Cloud

## 6. Struktur Proyek

```text
SPK-Rekrutmen-Pemain/
├── app.py
├── requirements.txt
└── data/
    ├── FC26_20250921.csv
    ├── FC26_Goalkeeper.csv
    ├── FC26_Defender.csv
    ├── FC26_Midfielder.csv
    └── FC26_Forward.csv
```

## 7. Link Aplikasi dan Repositori

**Aplikasi Online (Hosting Streamlit):**

https://spk-rekrutmen-pemain-7ts7dr2peqvsgt5b4slm3j.streamlit.app/

**Repositori GitHub:**

https://github.com/abidsabrizaki-arch/SPK-Rekrutmen-Pemain

## 8. Cara Menjalankan Aplikasi Secara Lokal

Pastikan Python sudah terpasang pada komputer.

Instal seluruh library yang dibutuhkan dengan perintah:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Aplikasi kemudian dapat diakses melalui browser menggunakan alamat lokal yang diberikan oleh Streamlit.

---

**SPK Rekrutmen Pemain Sepak Bola**

Sistem Pendukung Keputusan berbasis Random Forest, Permutation Feature Importance, dan TOPSIS.
