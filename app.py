import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold


# =====================================
# 1. KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Football Scouting Dashboard",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# 2. DESAIN DASHBOARD
# =====================================

st.markdown("""
<style>
/* Latar aplikasi */
.stApp {
    background: #F3F7F4 !important;
}
[data-testid="stAppViewContainer"] {
    background: #F3F7F4 !important;
}
.block-container {
    max-width: 1500px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #102F25 !important;
    border-right: 1px solid #244B3B;
}
section[data-testid="stSidebar"] > div {
    background: #102F25 !important;
}
section[data-testid="stSidebar"] * {
    color: #F5FFF8 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
    border-radius: 9px;
    padding: 7px 10px;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1C4937;
}

/* Tipografi */
h1, h2, h3 {
    color: #12372A !important;
    font-weight: 800 !important;
}
p, label {
    color: #34483D;
}

/* Banner */
.hero {
    background: linear-gradient(120deg, #12372A 0%, #176B45 100%);
    padding: 28px 30px;
    border-radius: 18px;
    margin-bottom: 22px;
    color: white !important;
    box-shadow: 0 8px 24px rgba(18,55,42,0.12);
}
.hero h1, .hero h2, .hero p, .hero span {
    color: white !important;
    margin: 0;
}
.hero p {
    opacity: 0.88;
    margin-top: 8px;
}

/* Kartu statistik */
div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DFEAE2 !important;
    border-radius: 15px !important;
    padding: 17px 19px !important;
    box-shadow: 0 4px 14px rgba(18,55,42,0.045) !important;
}
div[data-testid="stMetricLabel"] {
    color: #64766B !important;
}
div[data-testid="stMetricValue"] {
    color: #12372A !important;
    font-weight: 800 !important;
}

/* Tombol */
.stButton > button, .stDownloadButton > button {
    background: #176B45 !important;
    color: white !important;
    border: 0 !important;
    border-radius: 10px !important;
    min-height: 42px;
    font-weight: 650 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #0F5132 !important;
    color: white !important;
    border: 0 !important;
}

/* Container, tabel, expander */
div[data-testid="stDataFrame"] {
    border: 1px solid #DFEAE2 !important;
    border-radius: 12px !important;
}
details {
    background: #FFFFFF;
    border: 1px solid #DFEAE2;
    border-radius: 11px;
    padding: 4px 10px;
}
hr {
    border-color: #DFEAE2 !important;
}
div[data-testid="stAlert"] {
    border-radius: 11px !important;
}
.small-muted {
    color: #6D7D73;
    font-size: 0.9rem;
}
.section-kicker {
    color: #24845A;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.panel {
    background: #FFFFFF;
    border: 1px solid #DFEAE2;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 4px 14px rgba(18,55,42,0.04);
}
.player-highlight {
    background: linear-gradient(135deg, #12372A, #1B704A);
    color: white;
    border-radius: 16px;
    padding: 18px 20px;
}
.player-highlight * {
    color: white !important;
}
div[data-testid="stTextInput"] input {
    border-radius: 10px !important;
}
div[data-testid="stSelectbox"] > div > div {
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# 3. LOKASI DATASET DAN KRITERIA
# =====================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

FILE_DATASET = {
    "Goalkeeper": "FC26_Goalkeeper.csv",
    "Defender": "FC26_Defender.csv",
    "Midfielder": "FC26_Midfielder.csv",
    "Forward": "FC26_Forward.csv"
}

JUMLAH_DIHARAPKAN = {
    "Goalkeeper": 56,
    "Defender": 140,
    "Midfielder": 201,
    "Forward": 102
}

FITUR = {
    "Goalkeeper": [
        "potential",
        "goalkeeping_diving",
        "goalkeeping_handling",
        "goalkeeping_kicking",
        "goalkeeping_positioning",
        "goalkeeping_reflexes"
    ],
    "Defender": [
        "potential",
        "pace",
        "defending_marking_awareness",
        "defending_standing_tackle",
        "mentality_interceptions",
        "physic"
    ],
    "Midfielder": [
        "potential",
        "dribbling",
        "attacking_short_passing",
        "skill_long_passing",
        "skill_ball_control",
        "mentality_vision",
        "power_stamina"
    ],
    "Forward": [
        "potential",
        "pace",
        "dribbling",
        "attacking_finishing",
        "mentality_positioning",
        "power_shot_power"
    ]
}

TARGET = "overall"


# =====================================
# 4. FUNGSI MEMBACA DATASET
# =====================================

@st.cache_data
def muat_dataset():
    dataset_posisi = {}

    for posisi, nama_file in FILE_DATASET.items():
        path_file = DATA_DIR / nama_file

        if not path_file.exists():
            raise FileNotFoundError(
                f"File {nama_file} tidak ditemukan di folder data."
            )

        dataset_posisi[posisi] = pd.read_csv(path_file)

    return dataset_posisi


# =====================================
# 5. MEMUAT DAN MEMVALIDASI DATA
# =====================================

dataset_posisi = {}
validasi_berhasil = False
pesan_error = None

try:
    dataset_posisi = muat_dataset()
    validasi_berhasil = True

    for posisi, df in dataset_posisi.items():
        kolom_wajib = FITUR[posisi] + [TARGET, "player_id", "short_name"]
        kolom_tidak_ada = [
            kolom for kolom in kolom_wajib
            if kolom not in df.columns
        ]

        if kolom_tidak_ada:
            validasi_berhasil = False
            pesan_error = (
                f"{posisi}: kolom tidak ditemukan: {kolom_tidak_ada}"
            )
            break

        jumlah_missing = int(df[kolom_wajib].isnull().sum().sum())
        if jumlah_missing > 0:
            validasi_berhasil = False
            pesan_error = (
                f"{posisi}: terdapat {jumlah_missing} data kosong "
                "pada kolom wajib."
            )
            break

        if len(df) != JUMLAH_DIHARAPKAN[posisi]:
            validasi_berhasil = False
            pesan_error = (
                f"{posisi}: jumlah pemain {len(df)}, seharusnya "
                f"{JUMLAH_DIHARAPKAN[posisi]}."
            )
            break

except Exception as e:
    validasi_berhasil = False
    pesan_error = str(e)


# =====================================
# 6. SIDEBAR NAVIGASI
# =====================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 10px 4px 20px 4px;">
            <div style="font-size: 2.2rem;">⚽</div>
            <div style="font-size: 1.18rem; font-weight: 800;">
                FOOTBALL SCOUTING
            </div>
            <div style="font-size: 0.78rem; opacity: 0.75;">
                Decision Support System
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    if "menu_aktif" not in st.session_state:
        st.session_state["menu_aktif"] = "Beranda"

    halaman = st.radio(
        "NAVIGASI MENU",
        [
            "Beranda",
            "Dashboard",
            "Data Pemain",
            "Dataset Sendiri",
            "Random Forest & PFI",
            "Hasil TOPSIS"
        ],
        key="menu_aktif",
        label_visibility="visible"
    )

    st.markdown("---")
    st.caption("Integrasi Random Forest + TOPSIS")
    st.caption("FC 26 Player Dataset")


# =====================================
# 7. HEADER HALAMAN
# =====================================

if halaman != "Beranda":
    st.markdown(
        """
        <div class="hero">
            <div style="font-size:0.78rem; font-weight:800; letter-spacing:1.6px; opacity:0.82;">
                FOOTBALL SCOUTING • FC 26
            </div>
            <h1 style="font-size:2.15rem; margin-top:7px;">Football Recruitment Dashboard</h1>
            <p>Sistem Pendukung Keputusan untuk Prioritas Rekrutmen Pemain Sepak Bola</p>
            <div style="margin-top:17px; font-size:0.82rem; opacity:0.86;">
                RANDOM FOREST &nbsp; • &nbsp; PERMUTATION FEATURE IMPORTANCE &nbsp; • &nbsp; TOPSIS
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================
# 8. HALAMAN BERANDA
# =====================================

if halaman == "Beranda":
    st.markdown(
        """
        <div style="padding: 42px 36px; border-radius: 22px;
                    background: linear-gradient(120deg,#102F25,#1B704A);
                    box-shadow: 0 12px 30px rgba(16,47,37,.14);">
            <div style="color:#CBE8D6; font-size:.8rem; font-weight:800;
                        letter-spacing:2px;">FOOTBALL SCOUTING SYSTEM</div>
            <div style="color:white; font-size:2.5rem; line-height:1.15;
                        font-weight:850; margin-top:12px;">
                Temukan Pemain Sepak Bola<br>Terbaik untuk Direkrut
            </div>
            <div style="color:#E0EEE6; font-size:1.03rem; max-width:760px;
                        line-height:1.7; margin-top:16px;">
                Sistem Pendukung Keputusan untuk menentukan prioritas rekrutmen
                pemain berdasarkan atribut dan karakteristik setiap posisi.
            </div>
            <div style="color:#CBE8D6; font-size:.82rem; font-weight:700;
                        margin-top:22px;">
                RANDOM FOREST &nbsp; • &nbsp; PERMUTATION FEATURE IMPORTANCE &nbsp; • &nbsp; TOPSIS
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    if validasi_berhasil:
        total_pemain_beranda = sum(len(df) for df in dataset_posisi.values())
        b1, b2, b3 = st.columns(3)
        b1.metric("Total Pemain", f"{total_pemain_beranda:,}")
        b2.metric("Kelompok Posisi", "4")
        b3.metric("Status Dataset", "Siap dianalisis")
    else:
        st.error(f"Dataset belum siap: {pesan_error}")

    st.markdown("### Tentang Sistem")
    st.write(
        "Sistem ini mengintegrasikan Random Forest dan TOPSIS. "
        "Random Forest digunakan dalam proses pembentukan model, "
        "Permutation Feature Importance digunakan untuk memperoleh bobot "
        "kriteria, sedangkan TOPSIS digunakan untuk menghitung nilai "
        "preferensi dan menyusun peringkat pemain."
    )
    st.markdown("### Tahapan Penggunaan")
    alur1, alur2, alur3 = st.columns(3)

    with alur1:
        st.markdown("#### 01 · Data Pemain")
        st.write("Pilih posisi dan telusuri data pemain yang tersedia.")

    with alur2:
        st.markdown("#### 02 · Pembobotan Kriteria")
        st.write("Jalankan Random Forest dan PFI untuk memperoleh bobot kriteria.")

    with alur3:
        st.markdown("#### 03 · Perangkingan")
        st.write("Jalankan TOPSIS untuk mendapatkan urutan prioritas pemain.")

    def mulai_analisis():
        st.session_state["menu_aktif"] = "Dashboard"

    st.button(
        "MULAI ANALISIS →",
        on_click=mulai_analisis
    )

    st.caption(
        "Gunakan menu di sebelah kiri untuk membuka data pemain, "
        "pembobotan kriteria, dan hasil perangkingan."
    )

# =====================================
# 9. HALAMAN DASHBOARD
# =====================================

elif halaman == "Dashboard":

    st.subheader("Ringkasan Sistem")
    st.markdown(
        '<div class="small-muted">Ringkasan dataset dan tahapan analisis pemain.</div>',
        unsafe_allow_html=True
    )

    if validasi_berhasil:
        total_pemain = sum(len(df) for df in dataset_posisi.values())
        total_kriteria = sum(len(fitur) for fitur in FITUR.values())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Pemain", f"{total_pemain:,}")
        c2.metric("Posisi Pemain", len(dataset_posisi))
        c3.metric("Total Kriteria", total_kriteria)
        c4.metric(
            "Status Dataset",
            "Valid",
            help="Seluruh dataset lolos pemeriksaan kolom, jumlah data, dan missing value."
        )

        st.markdown('<div class="section-kicker">DATA OVERVIEW</div>', unsafe_allow_html=True)
        st.markdown("### Distribusi Pemain Berdasarkan Posisi")
        distribusi = pd.DataFrame({
            "Posisi": list(dataset_posisi.keys()),
            "Jumlah Pemain": [len(df) for df in dataset_posisi.values()]
        }).set_index("Posisi")
        st.bar_chart(distribusi, y="Jumlah Pemain", use_container_width=True)

        st.markdown('<div class="section-kicker">WORKFLOW</div>', unsafe_allow_html=True)
        st.markdown("### Alur Analisis")
        tahap1, tahap2, tahap3 = st.columns(3)
        with tahap1:
            st.markdown("#### 01 · Data Pemain")
            st.write("Memuat dan memvalidasi dataset pemain berdasarkan posisi.")
        with tahap2:
            st.markdown("#### 02 · Random Forest + PFI")
            st.write("Menghitung tingkat kepentingan dan bobot setiap kriteria.")
        with tahap3:
            st.markdown("#### 03 · TOPSIS")
            st.write("Menghitung nilai preferensi dan peringkat pemain.")

        st.success("Dataset berhasil dimuat dan siap dianalisis.")
    else:
        st.error(f"Dataset belum siap: {pesan_error}")
        st.info(
            "Pastikan folder data berada sejajar dengan app.py dan "
            "berisi empat file CSV sesuai nama yang ditentukan."
        )

    if "hasil_bobot" in st.session_state:
        st.success("Hasil pembobotan Random Forest dan PFI sudah tersedia.")
    else:
        st.info("Pembobotan belum dijalankan. Buka menu Random Forest & PFI.")

    if "hasil_topsis" in st.session_state:
        st.success("Hasil perangkingan TOPSIS sudah tersedia.")
    else:
        st.info("Perangkingan belum dijalankan. Buka menu Hasil TOPSIS.")


# =====================================
# 9. HALAMAN DATA PEMAIN
# =====================================

elif halaman == "Data Pemain":

    st.markdown('<div class="section-kicker">PLAYER DATABASE</div>', unsafe_allow_html=True)
    st.subheader("Eksplorasi Data Pemain")
    st.caption("Cari pemain, pilih posisi, dan saring data berdasarkan nilai Overall.")

    if not validasi_berhasil:
        st.error(f"Dataset belum siap: {pesan_error}")
    else:
        total_pemain = sum(len(df) for df in dataset_posisi.values())
        ringkasan = []
        for posisi, df in dataset_posisi.items():
            ringkasan.append({
                "Posisi": posisi,
                "Jumlah Pemain": len(df),
                "Jumlah Kriteria": len(FITUR[posisi]),
                "Missing Value": int(
                    df[FITUR[posisi] + [TARGET, "player_id", "short_name"]]
                    .isnull().sum().sum()
                ),
                "Status": "Valid"
            })

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Pemain", f"{total_pemain:,}")
        m2.metric("Jumlah Posisi", len(dataset_posisi))
        m3.metric("Status Dataset", "Valid")

        with st.expander("Lihat ringkasan validasi seluruh dataset"):
            st.dataframe(pd.DataFrame(ringkasan), use_container_width=True, hide_index=True)

        st.markdown("### Temukan Pemain")
        f1, f2, f3 = st.columns([1, 1.5, 1])
        with f1:
            posisi_pilihan = st.selectbox("Posisi pemain", list(dataset_posisi.keys()), key="data_posisi")
        df_asli = dataset_posisi[posisi_pilihan].copy()
        with f2:
            cari_pemain = st.text_input(
                "Cari nama pemain",
                placeholder="Contoh: Alisson, Mbappé, Bellingham...",
                key="cari_pemain_data"
            )
        with f3:
            urutan = st.selectbox(
                "Urutkan berdasarkan",
                ["Overall tertinggi", "Overall terendah", "Nama A–Z"],
                key="urutan_data"
            )

        nilai_min = int(df_asli[TARGET].min())
        nilai_max = int(df_asli[TARGET].max())
        batas_overall = st.slider(
            "Overall minimum", min_value=nilai_min, max_value=nilai_max,
            value=nilai_min, key=f"filter_overall_{posisi_pilihan}"
        )

        df_tampil = df_asli[df_asli[TARGET] >= batas_overall].copy()
        if cari_pemain.strip():
            df_tampil = df_tampil[df_tampil["short_name"].astype(str).str.contains(
                cari_pemain.strip(), case=False, na=False
            )]

        if urutan == "Overall tertinggi":
            df_tampil = df_tampil.sort_values(TARGET, ascending=False)
        elif urutan == "Overall terendah":
            df_tampil = df_tampil.sort_values(TARGET, ascending=True)
        else:
            df_tampil = df_tampil.sort_values("short_name", ascending=True)

        a, b = st.columns(2)
        a.metric("Pemain ditemukan", len(df_tampil))
        b.metric("Overall minimum", batas_overall)

        if not df_tampil.empty:
            st.markdown("### Daftar Pemain")
            kolom_tampil = [c for c in [
                "player_id", "short_name", "primary_position", "overall", "potential"
            ] + FITUR[posisi_pilihan] if c in df_tampil.columns]
            kolom_tampil = list(dict.fromkeys(kolom_tampil))
            nama_kolom = {
                "player_id": "ID Pemain", "short_name": "Nama Pemain",
                "primary_position": "Posisi", "overall": "Overall",
                "potential": "Potensi", "goalkeeping_diving": "Diving",
                "goalkeeping_handling": "Handling", "goalkeeping_kicking": "Kicking",
                "goalkeeping_positioning": "Positioning", "goalkeeping_reflexes": "Reflexes",
                "defending_marking_awareness": "Marking Awareness",
                "defending_standing_tackle": "Standing Tackle",
                "mentality_interceptions": "Interceptions",
                "attacking_short_passing": "Short Passing",
                "skill_long_passing": "Long Passing", "skill_ball_control": "Ball Control",
                "mentality_vision": "Vision", "power_stamina": "Stamina",
                "attacking_finishing": "Finishing", "mentality_positioning": "Positioning",
                "power_shot_power": "Shot Power", "pace": "Pace",
                "dribbling": "Dribbling", "physic": "Physical"
            }
            tabel_pemain = df_tampil[kolom_tampil].rename(columns=nama_kolom)
            st.dataframe(tabel_pemain, use_container_width=True, hide_index=True, height=430)
            st.download_button(
                "Unduh data hasil filter (CSV)",
                data=tabel_pemain.to_csv(index=False).encode("utf-8"),
                file_name=f"data_{posisi_pilihan.lower()}_terfilter.csv",
                mime="text/csv"
            )

            st.markdown("### Profil Singkat Pemain")
            pilihan_nama = st.selectbox(
                "Pilih pemain untuk melihat ringkasan atribut",
                df_tampil["short_name"].astype(str).tolist(),
                key="profil_pemain_pilihan"
            )
            profil = df_tampil[df_tampil["short_name"].astype(str) == pilihan_nama].iloc[0]
            kartu = f"""<div class="player-highlight">
                <div style="font-size:0.8rem; opacity:0.85;">PLAYER PROFILE · {posisi_pilihan.upper()}</div>
                <div style="font-size:1.7rem; font-weight:800; margin:5px 0;">{pilihan_nama}</div>
                <div style="font-size:0.95rem;">Overall: <b>{int(profil[TARGET])}</b> &nbsp; | &nbsp; Potential: <b>{int(profil['potential'])}</b></div>
            </div>"""
            st.markdown(kartu, unsafe_allow_html=True)
            fitur_profil = FITUR[posisi_pilihan]
            kolom_profil = st.columns(min(4, len(fitur_profil)))
            for i, fitur in enumerate(fitur_profil):
                kolom_profil[i % len(kolom_profil)].metric(
                    fitur.replace("_", " " ).title(), int(profil[fitur])
                )
        else:
            st.warning("Tidak ada pemain yang cocok dengan pencarian dan filter tersebut.")

        with st.expander("Lihat kriteria yang digunakan pada setiap posisi"):
            for posisi, daftar_fitur in FITUR.items():
                st.markdown(f"**{posisi}**")
                st.write(daftar_fitur)



# =====================================
# 10. HALAMAN DATASET SENDIRI
# =====================================

elif halaman == "Dataset Sendiri":

    st.markdown('<div class="section-kicker">CUSTOM DATASET</div>', unsafe_allow_html=True)
    st.subheader("Analisis Dataset Sendiri")
    st.write(
        "Unggah dataset CSV, tentukan alternatif dan kriteria, "
        "pilih jenis kriteria, lalu lakukan perangkingan menggunakan TOPSIS."
    )

    st.info(
        "Mode ini terpisah dari penelitian FC 26. Pengaturan dataset sendiri "
        "tidak mengubah data, bobot, maupun hasil penelitian FC 26."
    )

    file_custom = st.file_uploader(
        "Unggah dataset dalam format CSV",
        type=["csv"],
        key="upload_dataset_custom"
    )

    if file_custom is not None:
        try:
            df_custom_raw = pd.read_csv(file_custom)
            if df_custom_raw.empty:
                st.error("Dataset tidak memiliki baris data.")
            else:
                st.success(
                    f"Dataset berhasil dibaca: {len(df_custom_raw):,} baris "
                    f"dan {len(df_custom_raw.columns):,} kolom."
                )

                with st.expander("Pratinjau dataset", expanded=True):
                    st.dataframe(df_custom_raw.head(10), use_container_width=True, hide_index=True)

                kolom_semua = df_custom_raw.columns.tolist()
                kolom_numerik = [
                    kolom for kolom in kolom_semua
                    if pd.api.types.is_numeric_dtype(df_custom_raw[kolom])
                ]

                st.markdown("### 1. Tentukan kolom identitas")
                kolom_identitas = st.selectbox(
                    "Kolom nama alternatif",
                    options=kolom_semua,
                    key="custom_kolom_identitas"
                )

                st.markdown("### 2. Pilih kriteria")
                kandidat_kriteria = [
                    kolom for kolom in kolom_numerik
                    if kolom != kolom_identitas
                ]

                if not kandidat_kriteria:
                    st.warning(
                        "Dataset belum memiliki kolom numerik yang dapat digunakan "
                        "sebagai kriteria TOPSIS."
                    )
                else:
                    kriteria_dipilih = st.multiselect(
                        "Pilih satu atau lebih kolom kriteria numerik",
                        options=kandidat_kriteria,
                        default=kandidat_kriteria[:min(3, len(kandidat_kriteria))],
                        key="custom_kriteria"
                    )

                    st.markdown("### 3. Tentukan jenis setiap kriteria")
                    jenis_kriteria = {}
                    if kriteria_dipilih:
                        kolom_jenis = st.columns(min(3, len(kriteria_dipilih)))
                        for i, kriteria in enumerate(kriteria_dipilih):
                            with kolom_jenis[i % len(kolom_jenis)]:
                                jenis_kriteria[kriteria] = st.selectbox(
                                    f"{kriteria}",
                                    options=["Benefit", "Cost"],
                                    index=0,
                                    key=f"jenis_custom_{kriteria}"
                                )

                    st.markdown("### 4. Pilih metode pembobotan")
                    target_opsi = ["Tidak menggunakan target"] + [
                        kolom for kolom in kolom_numerik
                        if kolom not in kriteria_dipilih
                    ]
                    target_pilihan = st.selectbox(
                        "Kolom target (opsional)",
                        options=target_opsi,
                        help=(
                            "Target numerik diperlukan jika ingin menggunakan "
                            "Random Forest + PFI. Kolom target tidak menjadi kriteria TOPSIS."
                        ),
                        key="custom_target"
                    )

                    metode_opsi = ["Bobot sama rata", "Bobot manual"]
                    if target_pilihan != "Tidak menggunakan target":
                        metode_opsi.insert(0, "Random Forest + PFI")

                    metode_bobot = st.radio(
                        "Metode pembobotan",
                        options=metode_opsi,
                        horizontal=True,
                        key="custom_metode_bobot"
                    )

                    bobot_manual = {}
                    if metode_bobot == "Bobot manual" and kriteria_dipilih:
                        st.caption("Masukkan bobot awal setiap kriteria. Sistem akan menormalisasikannya.")
                        for i, kriteria in enumerate(kriteria_dipilih):
                            bobot_manual[kriteria] = st.number_input(
                                f"Bobot {kriteria}",
                                min_value=0.0,
                                value=1.0,
                                step=0.1,
                                key=f"bobot_manual_{kriteria}"
                            )

                    st.markdown("### 5. Jalankan analisis")
                    if st.button(
                        "▶ Proses Dataset dan Hitung TOPSIS",
                        use_container_width=True,
                        type="primary",
                        disabled=(len(kriteria_dipilih) == 0)
                    ):
                        try:
                            kolom_diperlukan = [kolom_identitas] + kriteria_dipilih
                            if metode_bobot == "Random Forest + PFI":
                                kolom_diperlukan.append(target_pilihan)

                            df_kerja = df_custom_raw[kolom_diperlukan].copy()
                            for kolom in kriteria_dipilih:
                                df_kerja[kolom] = pd.to_numeric(
                                    df_kerja[kolom], errors="coerce"
                                )
                            if metode_bobot == "Random Forest + PFI":
                                df_kerja[target_pilihan] = pd.to_numeric(
                                    df_kerja[target_pilihan], errors="coerce"
                                )

                            jumlah_awal = len(df_kerja)
                            df_kerja = df_kerja.replace([np.inf, -np.inf], np.nan)
                            df_kerja = df_kerja.dropna(subset=kolom_diperlukan).copy()

                            if len(df_kerja) < 2:
                                raise ValueError(
                                    "Minimal diperlukan dua alternatif dengan data lengkap."
                                )
                            if df_kerja[kolom_identitas].astype(str).str.strip().eq("").any():
                                raise ValueError("Kolom identitas memiliki nama alternatif kosong.")
                            if any(df_kerja[k].nunique() == 0 for k in kriteria_dipilih):
                                raise ValueError("Ada kriteria yang tidak memiliki nilai valid.")

                            X = df_kerja[kriteria_dipilih].astype(float)
                            if metode_bobot == "Random Forest + PFI":
                                if len(df_kerja) < 5:
                                    raise ValueError(
                                        "Random Forest + PFI membutuhkan minimal 5 baris "
                                        "data untuk proses 5-Fold."
                                    )
                                y = df_kerja[target_pilihan].astype(float)
                                if y.nunique() < 2:
                                    raise ValueError(
                                        "Kolom target harus memiliki variasi nilai."
                                    )

                                kf_custom = KFold(
                                    n_splits=5, shuffle=True, random_state=42
                                )
                                pfi_custom = []
                                for train_idx, valid_idx in kf_custom.split(X):
                                    model_custom = RandomForestRegressor(
                                        n_estimators=300,
                                        random_state=42,
                                        n_jobs=-1
                                    )
                                    model_custom.fit(
                                        X.iloc[train_idx], y.iloc[train_idx]
                                    )
                                    hasil_custom = permutation_importance(
                                        model_custom,
                                        X.iloc[valid_idx],
                                        y.iloc[valid_idx],
                                        scoring="neg_mean_absolute_error",
                                        n_repeats=10,
                                        random_state=42,
                                        n_jobs=-1
                                    )
                                    pfi_custom.append(hasil_custom.importances_mean)

                                nilai_pfi = np.mean(pfi_custom, axis=0)
                                nilai_pfi = np.clip(nilai_pfi, 0, None)
                                if nilai_pfi.sum() <= 0:
                                    raise ValueError(
                                        "Seluruh nilai PFI tidak positif. "
                                        "Gunakan bobot manual atau sama rata."
                                    )
                                bobot = nilai_pfi / nilai_pfi.sum()
                                rincian_bobot = pd.DataFrame({
                                    "Kriteria": kriteria_dipilih,
                                    "Bobot": bobot
                                })
                            elif metode_bobot == "Bobot manual":
                                nilai_bobot = np.array(
                                    [bobot_manual[k] for k in kriteria_dipilih],
                                    dtype=float
                                )
                                if np.any(nilai_bobot < 0) or nilai_bobot.sum() <= 0:
                                    raise ValueError(
                                        "Bobot manual harus bernilai nonnegatif "
                                        "dan jumlahnya lebih besar dari nol."
                                    )
                                bobot = nilai_bobot / nilai_bobot.sum()
                                rincian_bobot = pd.DataFrame({
                                    "Kriteria": kriteria_dipilih,
                                    "Bobot": bobot
                                })
                            else:
                                bobot = np.repeat(
                                    1 / len(kriteria_dipilih), len(kriteria_dipilih)
                                )
                                rincian_bobot = pd.DataFrame({
                                    "Kriteria": kriteria_dipilih,
                                    "Bobot": bobot
                                })

                            # TOPSIS dengan arah Benefit/Cost yang dipilih pengguna.
                            penyebut = np.sqrt((X ** 2).sum(axis=0))
                            penyebut = penyebut.replace(0, 1)
                            X_normalisasi = X / penyebut
                            X_terbobot = X_normalisasi.to_numpy() * bobot

                            arah_benefit = np.array([
                                jenis_kriteria[k] == "Benefit"
                                for k in kriteria_dipilih
                            ])
                            solusi_positif = np.where(
                                arah_benefit,
                                X_terbobot.max(axis=0),
                                X_terbobot.min(axis=0)
                            )
                            solusi_negatif = np.where(
                                arah_benefit,
                                X_terbobot.min(axis=0),
                                X_terbobot.max(axis=0)
                            )

                            jarak_positif = np.sqrt(
                                ((X_terbobot - solusi_positif) ** 2).sum(axis=1)
                            )
                            jarak_negatif = np.sqrt(
                                ((X_terbobot - solusi_negatif) ** 2).sum(axis=1)
                            )
                            total_jarak = jarak_positif + jarak_negatif
                            preferensi = np.divide(
                                jarak_negatif,
                                total_jarak,
                                out=np.zeros_like(jarak_negatif),
                                where=total_jarak != 0
                            )

                            hasil_custom = pd.DataFrame({
                                "Alternatif": df_kerja[kolom_identitas].astype(str).values,
                                "Nilai_Preferensi": preferensi
                            })
                            hasil_custom["Peringkat"] = (
                                hasil_custom["Nilai_Preferensi"]
                                .rank(method="min", ascending=False)
                                .astype(int)
                            )
                            hasil_custom = hasil_custom.sort_values(
                                "Nilai_Preferensi", ascending=False
                            ).reset_index(drop=True)

                            st.session_state["hasil_topsis_custom"] = hasil_custom
                            st.session_state["bobot_custom"] = rincian_bobot
                            st.session_state["info_custom"] = {
                                "file": file_custom.name,
                                "metode": metode_bobot,
                                "jumlah_awal": jumlah_awal,
                                "jumlah_dipakai": len(df_kerja),
                                "kriteria": list(kriteria_dipilih),
                                "jenis": dict(jenis_kriteria)
                            }
                            st.success("Analisis dataset sendiri berhasil diselesaikan.")
                        except Exception as e:
                            st.error(f"Analisis dataset sendiri gagal: {e}")

                    if "hasil_topsis_custom" in st.session_state:
                        info_custom = st.session_state.get("info_custom", {})
                        st.markdown("---")
                        st.markdown("### Hasil Analisis Dataset Sendiri")
                        if info_custom.get("file") == file_custom.name:
                            st.caption(
                                f"Metode pembobotan: {info_custom.get('metode')} · "
                                f"Alternatif digunakan: {info_custom.get('jumlah_dipakai')} "
                                f"dari {info_custom.get('jumlah_awal')}"
                            )
                            st.markdown("#### Bobot Kriteria")
                            st.dataframe(
                                st.session_state["bobot_custom"].round(6),
                                use_container_width=True,
                                hide_index=True
                            )
                            st.markdown("#### Hasil Perangkingan TOPSIS")
                            st.dataframe(
                                st.session_state["hasil_topsis_custom"].round(6),
                                use_container_width=True,
                                hide_index=True
                            )
                            csv_custom = st.session_state["hasil_topsis_custom"].to_csv(
                                index=False
                            ).encode("utf-8")
                            st.download_button(
                                "Unduh Hasil TOPSIS Dataset Sendiri (CSV)",
                                data=csv_custom,
                                file_name="hasil_topsis_dataset_sendiri.csv",
                                mime="text/csv",
                                key="download_custom_topsis"
                            )
        except Exception as e:
            st.error(f"File CSV tidak dapat dibaca: {e}")


# =====================================
# 10. HALAMAN RANDOM FOREST DAN PFI
# =====================================

elif halaman == "Random Forest & PFI":

    st.subheader("Pembobotan Kriteria dengan Random Forest")
    st.write(
        "Permutation Feature Importance (PFI) digunakan untuk "
        "mengukur kontribusi setiap kriteria terhadap prediksi Overall."
    )

    if not validasi_berhasil:
        st.error(f"Dataset belum siap: {pesan_error}")
    else:
        st.info(
            "Pengaturan: 5-Fold KFold, 300 pohon Random Forest, "
            "30 pengulangan PFI, dan random_state = 42."
        )

        if st.button(
            "▶ Mulai Perhitungan Random Forest dan PFI",
            use_container_width=True
        ):
            hasil_bobot = {}
            hasil_pfi = {}

            N_ESTIMATORS = 300
            N_SPLITS = 5
            N_REPEATS = 30
            RANDOM_STATE = 42

            try:
                progress = st.progress(0)
                status = st.empty()

                for nomor, (posisi, df) in enumerate(dataset_posisi.items()):
                    status.info(
                        f"Sedang menghitung Random Forest dan PFI: {posisi}"
                    )

                    X = df[FITUR[posisi]].copy()
                    y = df[TARGET].copy()

                    kf = KFold(
                        n_splits=N_SPLITS,
                        shuffle=True,
                        random_state=RANDOM_STATE
                    )

                    pfi_per_fold = []

                    for train_idx, valid_idx in kf.split(X):
                        X_train = X.iloc[train_idx]
                        X_valid = X.iloc[valid_idx]
                        y_train = y.iloc[train_idx]
                        y_valid = y.iloc[valid_idx]

                        model = RandomForestRegressor(
                            n_estimators=N_ESTIMATORS,
                            random_state=RANDOM_STATE,
                            n_jobs=-1
                        )
                        model.fit(X_train, y_train)

                        hasil = permutation_importance(
                            model,
                            X_valid,
                            y_valid,
                            scoring="neg_mean_absolute_error",
                            n_repeats=N_REPEATS,
                            random_state=RANDOM_STATE,
                            n_jobs=-1
                        )

                        pfi_per_fold.append(hasil.importances_mean)

                    rata_pfi = np.mean(pfi_per_fold, axis=0)

                    df_pfi = pd.DataFrame({
                        "Kriteria": FITUR[posisi],
                        "PFI": rata_pfi
                    })

                    df_pfi["PFI_Positive"] = df_pfi["PFI"].clip(lower=0)
                    total_pfi = df_pfi["PFI_Positive"].sum()

                    if total_pfi <= 0:
                        raise ValueError(
                            f"Total PFI positif untuk {posisi} adalah 0."
                        )

                    df_pfi["Bobot"] = (
                        df_pfi["PFI_Positive"] / total_pfi
                    )

                    df_pfi = df_pfi.sort_values(
                        by="Bobot",
                        ascending=False
                    ).reset_index(drop=True)

                    hasil_pfi[posisi] = df_pfi
                    hasil_bobot[posisi] = (
                        df_pfi.set_index("Kriteria")["Bobot"]
                    )

                    progress.progress((nomor + 1) / len(dataset_posisi))

                st.session_state["hasil_pfi"] = hasil_pfi
                st.session_state["hasil_bobot"] = hasil_bobot
                status.success("Perhitungan Random Forest dan PFI selesai!")
                st.rerun()

            except Exception as e:
                st.error(f"Perhitungan gagal: {e}")

    if "hasil_pfi" in st.session_state:
        st.markdown("### Hasil Bobot Kriteria")
        posisi_bobot = st.selectbox(
            "Pilih posisi untuk melihat bobot",
            list(st.session_state["hasil_pfi"].keys()),
            key="pilihan_bobot"
        )

        df_pfi = st.session_state["hasil_pfi"][posisi_bobot]

        left, right = st.columns([1.15, 1])
        with left:
            st.dataframe(
                df_pfi.round(6),
                use_container_width=True,
                hide_index=True
            )
        with right:
            st.markdown("#### Visualisasi Bobot")
            chart_data = df_pfi.set_index("Kriteria")[["Bobot"]]
            st.bar_chart(chart_data, use_container_width=True)

        st.metric(
            f"Total Bobot {posisi_bobot}",
            f"{df_pfi['Bobot'].sum():.6f}"
        )

        csv_pfi = df_pfi.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Bobot PFI (CSV)",
            data=csv_pfi,
            file_name=f"bobot_pfi_{posisi_bobot.lower()}.csv",
            mime="text/csv"
        )
    else:
        st.warning(
            "Belum ada hasil pembobotan. Tekan tombol perhitungan di atas."
        )


# =====================================
# 11. HALAMAN HASIL TOPSIS
# =====================================

elif halaman == "Hasil TOPSIS":

    st.subheader("Perangkingan Pemain Menggunakan TOPSIS")
    st.write(
        "TOPSIS menghitung nilai preferensi pemain berdasarkan "
        "bobot kriteria dari Random Forest dan PFI."
    )

    if not validasi_berhasil:
        st.error(f"Dataset belum siap: {pesan_error}")

    elif "hasil_bobot" not in st.session_state:
        st.warning(
            "Jalankan pembobotan Random Forest dan PFI terlebih dahulu "
            "melalui menu Random Forest & PFI."
        )

    else:
        if st.button(
            "▶ Mulai Perhitungan TOPSIS",
            use_container_width=True
        ):
            hasil_topsis = {}

            try:
                progress = st.progress(0)
                status = st.empty()

                for nomor, (posisi, df) in enumerate(dataset_posisi.items()):
                    status.info(f"Sedang menghitung TOPSIS: {posisi}")

                    # 1. Mengambil data kriteria
                    X = df[FITUR[posisi]].astype(float).copy()

                    # 2. Mengambil bobot dari hasil PFI
                    bobot = (
                        st.session_state["hasil_bobot"][posisi]
                        .reindex(FITUR[posisi])
                        .to_numpy()
                    )

                    # 3. Normalisasi matriks keputusan
                    penyebut = np.sqrt((X ** 2).sum(axis=0))
                    penyebut = penyebut.replace(0, 1)
                    X_normalisasi = X / penyebut

                    # 4. Matriks normalisasi terbobot
                    X_terbobot = X_normalisasi.to_numpy() * bobot

                    # 5. Solusi ideal positif dan negatif
                    solusi_positif = X_terbobot.max(axis=0)
                    solusi_negatif = X_terbobot.min(axis=0)

                    # 6. Menghitung jarak ke solusi ideal
                    jarak_positif = np.sqrt(
                        ((X_terbobot - solusi_positif) ** 2).sum(axis=1)
                    )
                    jarak_negatif = np.sqrt(
                        ((X_terbobot - solusi_negatif) ** 2).sum(axis=1)
                    )

                    # 7. Menghitung nilai preferensi
                    total_jarak = jarak_positif + jarak_negatif
                    nilai_preferensi = np.divide(
                        jarak_negatif,
                        total_jarak,
                        out=np.zeros_like(jarak_negatif),
                        where=total_jarak != 0
                    )

                    # 8. Membuat tabel hasil
                    df_hasil = df[
                        ["player_id", "short_name", TARGET]
                    ].copy()

                    df_hasil["Nilai_Preferensi"] = nilai_preferensi
                    df_hasil["Peringkat"] = (
                        df_hasil["Nilai_Preferensi"]
                        .rank(method="min", ascending=False)
                        .astype(int)
                    )

                    df_hasil = df_hasil.sort_values(
                        by="Nilai_Preferensi",
                        ascending=False
                    ).reset_index(drop=True)

                    hasil_topsis[posisi] = df_hasil
                    progress.progress((nomor + 1) / len(dataset_posisi))

                st.session_state["hasil_topsis"] = hasil_topsis
                status.success("Perhitungan TOPSIS selesai!")
                st.rerun()

            except Exception as e:
                st.error(f"Perhitungan TOPSIS gagal: {e}")

    if "hasil_topsis" in st.session_state:
        st.markdown('<div class="section-kicker">PLAYER RANKING</div>', unsafe_allow_html=True)
        st.markdown("### Hasil Perangkingan Pemain")

        posisi_hasil = st.selectbox(
            "Pilih posisi pemain",
            list(st.session_state["hasil_topsis"].keys()),
            key="pilihan_ranking"
        )

        df_hasil = st.session_state["hasil_topsis"][posisi_hasil].copy()
        df_hasil = df_hasil.sort_values(
            "Nilai_Preferensi", ascending=False
        ).reset_index(drop=True)

        pemain_teratas = df_hasil.iloc[0]
        top1, top2, top3 = st.columns(3)
        top1.metric("Jumlah Pemain", len(df_hasil))
        top2.metric(
            "Nilai Preferensi Tertinggi",
            f"{pemain_teratas['Nilai_Preferensi']:.6f}"
        )
        top3.metric(
            "Overall Pemain Teratas",
            int(pemain_teratas[TARGET])
        )

        st.markdown(
            f"""
            <div class="player-highlight">
                <div style="font-size:0.76rem; letter-spacing:1.3px; font-weight:800; opacity:0.8;">
                    REKOMENDASI PERINGKAT PERTAMA • {posisi_hasil.upper()}
                </div>
                <div style="font-size:1.75rem; font-weight:850; margin-top:5px;">
                    🏆 {pemain_teratas['short_name']}
                </div>
                <div style="margin-top:5px; font-size:0.94rem;">
                    Nilai preferensi {pemain_teratas['Nilai_Preferensi']:.6f}
                    &nbsp; | &nbsp; Overall {int(pemain_teratas[TARGET])}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("#### 🏅 10 Pemain Teratas")
        top10 = df_hasil.head(10).copy()
        top10 = top10.rename(columns={
            "player_id": "ID Pemain",
            "short_name": "Nama Pemain",
            "overall": "Overall",
            "Nilai_Preferensi": "Nilai Preferensi",
            "Peringkat": "Peringkat"
        })
        st.dataframe(
            top10.round(6),
            use_container_width=True,
            hide_index=True,
            height=390
        )

        st.markdown("#### Cari dan Filter Pemain")
        cari_ranking = st.text_input(
            "Cari nama pemain pada hasil TOPSIS",
            placeholder="Masukkan nama pemain...",
            key="cari_ranking"
        )
        min_nilai = st.slider(
            "Nilai preferensi minimum",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.01
        )

        hasil_filter = df_hasil[
            df_hasil["Nilai_Preferensi"] >= min_nilai
        ].copy()

        if cari_ranking.strip():
            hasil_filter = hasil_filter[
                hasil_filter["short_name"].astype(str).str.contains(
                    cari_ranking.strip(), case=False, na=False
                )
            ]

        hasil_filter = hasil_filter.rename(columns={
            "player_id": "ID Pemain",
            "short_name": "Nama Pemain",
            "overall": "Overall",
            "Nilai_Preferensi": "Nilai Preferensi",
            "Peringkat": "Peringkat"
        })

        st.dataframe(
            hasil_filter.round(6),
            use_container_width=True,
            hide_index=True,
            height=360
        )
        st.caption(f"Ditemukan {len(hasil_filter)} pemain sesuai filter.")

        csv_hasil = df_hasil.to_csv(index=False).encode("utf-8")
        st.download_button(
            f"Unduh Hasil Lengkap {posisi_hasil} (CSV)",
            data=csv_hasil,
            file_name=f"hasil_topsis_{posisi_hasil.lower()}.csv",
            mime="text/csv"
        )
    else:
        st.info(
            "Hasil TOPSIS belum tersedia. Jalankan perhitungan TOPSIS "
            "untuk menampilkan peringkat pemain."
        )


# =====================================
# 12. FOOTER
# =====================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#718176; font-size:0.82rem;">
        Sistem Pendukung Keputusan Rekrutmen Pemain Sepak Bola<br>
        Random Forest · Permutation Feature Importance · TOPSIS
    </div>
    """,
    unsafe_allow_html=True
)
