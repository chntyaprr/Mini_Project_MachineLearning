import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Deteksi Stunting Balita", page_icon="🍼", layout="wide")


@st.cache_resource
def muat_artefak():
    models = {
        "Decision Tree": joblib.load("model_dt.pkl"),
        "SVM": joblib.load("model_svm.pkl"),
        "Naive Bayes": joblib.load("model_nb.pkl"),
    }
    ref_stats = joblib.load("ref_stats.pkl")
    meta = joblib.load("metadata.pkl")
    return models, ref_stats, meta


models, ref_stats, meta = muat_artefak()
kelas = meta["classes"]
terbaik = meta["terbaik"]
metrik = meta["metrik"]
cms = meta["cm"]
X_uji, y_uji = meta["uji"]["X"], meta["uji"]["y"]
feature_cols = meta["feature_cols"]
TOTAL_AWAL = meta.get("total_awal", 120_999)
TOTAL_BERSIH = meta.get("total_bersih", 39_425)

TAMPIL = {"Naive Bayes": "Naïve Bayes"}
IKON = {"Decision Tree": "🌳", "SVM": "🎯", "Naive Bayes": "🎲"}
DESKRIPSI = {
    "Decision Tree": "Membentuk pohon keputusan yang terdiri dari node akar, node internal, dan daun. "
                     "Setiap percabangan memeriksa satu fitur, sehingga aturannya mudah dibaca dan ditelusuri.",
    "SVM": "Mencari hyperplane yang ideal berdasarkan maksimalisasi margin antarkelas. "
           "Dengan kernel RBF, SVM dapat memisahkan data yang tidak terpisah secara linear.",
    "Naive Bayes": "Memanfaatkan teorema Bayes untuk menghitung peluang tiap kelas berdasarkan data sebelumnya, "
                   "dengan asumsi fitur saling bebas.",
}

INFO = {
    "normal": {"judul": "Normal", "warna": "#2e9e6b",
               "arti": "Tinggi badan anak sesuai dengan umurnya.",
               "saran": "Pertahankan makanan bergizi seimbang dan tetap timbang serta ukur anak ke posyandu setiap bulan."},
    "tinggi": {"judul": "Tinggi", "warna": "#2f80ed",
               "arti": "Tinggi badan anak di atas rata-rata untuk umurnya.",
               "saran": "Pertumbuhan baik. Tetap beri makanan bergizi seimbang dan pantau rutin di posyandu."},
    "stunted": {"judul": "Pendek (Stunting)", "warna": "#f2994a",
                "arti": "Anak lebih pendek dari yang seharusnya untuk umurnya.",
                "saran": "Konsultasikan ke bidan atau puskesmas. Perbaiki asupan makanan, terutama lauk berprotein seperti telur, ikan, dan daging, serta pantau tiap bulan."},
    "severely stunted": {"judul": "Sangat Pendek (Stunting Berat)", "warna": "#e04b4b",
                         "arti": "Anak jauh lebih pendek dari yang seharusnya untuk umurnya.",
                         "saran": "Segera bawa anak ke puskesmas atau tenaga kesehatan untuk pemeriksaan dan penanganan lebih lanjut."},
}

st.markdown("""
<style>
[data-testid="stSidebar"] {background: linear-gradient(180deg, #14b8a6, #3b82f6);}
[data-testid="stSidebar"] * {color: #ffffff !important;}
.banner {background: linear-gradient(90deg, #14b8a6, #3b82f6); padding: 22px 28px;
         border-radius: 16px; color: white; margin-bottom: 18px;}
.banner h1 {color: white; margin: 0; font-size: 1.9rem; padding: 0;}
.banner p {margin: 4px 0 0 0; opacity: .9;}
.hasil-utama {color: white; padding: 26px; border-radius: 18px; margin: 8px 0 12px 0;}
.hasil-utama h2 {color: white; margin: 4px 0 8px 0; font-size: 2rem; padding: 0;}
.hasil-utama .saran {background: rgba(255,255,255,.18); border-radius: 12px; padding: 12px 16px; margin-top: 14px;}
.kartu {color: white; padding: 14px; border-radius: 12px; text-align: center;
        font-weight: 700; font-size: 1.1rem; margin-bottom: 10px;}
.stFormSubmitButton > button {background: linear-gradient(90deg, #14b8a6, #3b82f6); color: white;
        border: none; border-radius: 10px; padding: 8px 28px; font-weight: 600;}
.stFormSubmitButton > button:hover {filter: brightness(1.1); color: white;}
.hero {background: radial-gradient(circle at 88% 18%, rgba(255,255,255,.28), transparent 38%),
       radial-gradient(circle at 8% 100%, rgba(255,255,255,.18), transparent 35%),
       linear-gradient(120deg, #0d9488, #14b8a6 45%, #3b82f6);
       border-radius: 24px; padding: 44px 40px; color: white; margin-bottom: 18px;
       display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 28px;
       box-shadow: 0 10px 30px rgba(20,184,166,.28);}
.hero-kiri {flex: 1 1 380px;}
.hero h1 {color: white; font-size: 2.5rem; line-height: 1.2; margin: 14px 0 12px 0; padding: 0;}
.hero p {font-size: 1.08rem; opacity: .96; margin: 0 0 18px 0; max-width: 560px;}
.sorot {background: rgba(255,255,255,.22); border-radius: 10px; padding: 0 10px;}
.lencana {display: inline-block; background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.4);
          border-radius: 999px; padding: 5px 14px; font-size: .85rem; font-weight: 600;}
.chips span {display: inline-block; background: #fff; color: #0f766e; border-radius: 999px;
             padding: 6px 14px; margin: 0 8px 8px 0; font-weight: 700; font-size: .88rem;}
.hero-kanan {flex: 0 1 320px; text-align: center;}
.balon {font-size: 4.2rem; display: inline-block; animation: melayang 3s ease-in-out infinite;}
@keyframes melayang {0%, 100% {transform: translateY(0);} 50% {transform: translateY(-12px);}}
.mock {background: #fff; color: #134e4a; border-radius: 18px; padding: 18px 20px; text-align: left;
       box-shadow: 0 12px 28px rgba(0,0,0,.18); margin-top: 6px;}
.mock small {color: #64748b;}
.mock .hasil {font-size: 1.5rem; font-weight: 800; color: #2e9e6b; margin: 4px 0;}
.mock .garis {height: 8px; border-radius: 6px; background: #e2e8f0; margin-top: 10px; overflow: hidden;}
.mock .garis div {height: 100%; background: linear-gradient(90deg, #14b8a6, #3b82f6);}
.stat {background: #fff; border-radius: 16px; padding: 18px 20px; min-height: 128px; box-shadow: 0 3px 12px rgba(0,0,0,.07);
       border-top: 4px solid #14b8a6;}
.stat b {font-size: 1.8rem; display: block; color: #0f766e;}
.stat span {color: #475569; font-size: .88rem;}
.seksi {text-align: center; margin: 38px 0 18px 0;}
.seksi h2 {font-size: 1.75rem; margin: 0; padding: 0; color: #0f766e;}
.seksi p {color: #475569; margin: 6px 0 0 0;}
.seksi::after {content: ""; display: block; width: 70px; height: 4px; border-radius: 4px; margin: 12px auto 0 auto;
               background: linear-gradient(90deg, #14b8a6, #3b82f6);}
.info {border-radius: 18px; padding: 22px; min-height: 200px; transition: transform .2s, box-shadow .2s;}
.info:hover {transform: translateY(-5px); box-shadow: 0 12px 24px rgba(0,0,0,.1);}
.info .ikon {width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
             font-size: 1.4rem; margin-bottom: 14px; color: white;}
.info h4 {margin: 0 0 8px 0; padding: 0; font-size: 1.08rem;}
.info p {margin: 0; font-size: .92rem; color: #334155;}
.biru {background: #e0ecff;} .biru .ikon {background: #3b82f6;}
.hijau {background: #dcfce7;} .hijau .ikon {background: #16a34a;}
.kuning {background: #fef3c7;} .kuning .ikon {background: #f59e0b;}
.ungu {background: #ede9fe;} .ungu .ikon {background: #8b5cf6;}
.status {border-radius: 18px; padding: 22px 18px; color: white; min-height: 170px; text-align: center;
         transition: transform .2s;}
.status:hover {transform: translateY(-5px);}
.status .emoji {font-size: 2rem;}
.status h4 {color: white; margin: 6px 0 6px 0; padding: 0; font-size: 1.05rem;}
.status p {margin: 0; font-size: .88rem; opacity: .95;}
.alur {border-radius: 16px; padding: 20px 14px; text-align: center; background: #fff;
       box-shadow: 0 3px 12px rgba(0,0,0,.07); min-height: 150px;}
.alur .no {width: 34px; height: 34px; line-height: 34px; border-radius: 50%; margin: 0 auto 10px auto; color: white;
           font-weight: 800; background: linear-gradient(135deg, #14b8a6, #3b82f6);}
.alur b {display: block; margin-bottom: 6px; color: #0f766e;}
.alur span {font-size: .85rem; color: #475569;}
.panah {text-align: center; font-size: 1.8rem; padding-top: 58px; color: #14b8a6;}
.kartu-bar {background: #fff; border-radius: 18px; padding: 22px 24px; box-shadow: 0 3px 12px rgba(0,0,0,.07);}
.bar-baris {display: flex; align-items: center; gap: 14px; margin: 12px 0;}
.bar-nama {flex: 0 0 150px; font-weight: 700; color: #134e4a;}
.bar-lintasan {flex: 1; background: #e2e8f0; border-radius: 10px; height: 20px; overflow: hidden;}
.bar-isi {height: 100%; border-radius: 10px; background: linear-gradient(90deg, #14b8a6, #3b82f6);}
.bar-nilai {flex: 0 0 70px; text-align: right; font-weight: 700; color: #0f766e;}
.penutup {background: linear-gradient(120deg, #3b82f6, #14b8a6); border-radius: 22px; padding: 30px; color: white;
          text-align: center; margin: 34px 0 14px 0;}
.penutup h2 {color: white; margin: 0 0 6px 0; padding: 0;}
.penutup p {margin: 0; opacity: .95;}
a[data-testid="stPageLink-NavLink"] {background: linear-gradient(90deg, #14b8a6, #3b82f6); border-radius: 12px;
    justify-content: center; font-weight: 700; padding: 8px 14px;}
a[data-testid="stPageLink-NavLink"] * {color: #ffffff !important;}
a[data-testid="stPageLink-NavLink"]:hover {filter: brightness(1.08);}
</style>
""", unsafe_allow_html=True)


# ---------- fungsi bantu ----------
def banner(judul, teks):
    st.markdown(f"<div class='banner'><h1>{judul}</h1><p>{teks}</p></div>", unsafe_allow_html=True)


def buat_fitur(umur, jk_str, tinggi):
    jk = 0 if jk_str == "Laki-laki" else 1
    row = ref_stats[(ref_stats["umur"] == umur) & (ref_stats["jk"] == jk)]
    if not row.empty:
        mean_tb = float(row["mean_tb"].iloc[0])
        std_tb = float(row["std_tb"].iloc[0]) or 1e-6
        median_tb = float(row["median_tb"].iloc[0])
        z_tinggi = (tinggi - mean_tb) / std_tb
        selisih_median = tinggi - median_tb
    else:
        z_tinggi = 0.0
        selisih_median = 0.0
    return pd.DataFrame(
        [[umur, jk, tinggi, z_tinggi, selisih_median]],
        columns=feature_cols,
    )


def form_input(kunci):
    with st.form(f"form_{kunci}"):
        c1, c2, c3 = st.columns(3)
        umur = c1.number_input("Umur anak (bulan)", min_value=0, max_value=60, value=12, step=1, key=f"umur_{kunci}")
        jk = c2.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan"], key=f"jk_{kunci}")
        tinggi = c3.number_input("Tinggi/panjang badan (cm)", min_value=30.0, max_value=140.0, value=75.0,
                                 step=0.1, key=f"tinggi_{kunci}")
        kirim = st.form_submit_button("Prediksi")
    x = buat_fitur(umur, jk, tinggi)
    return kirim, umur, x


def prediksi(nama, x, umur):
    m = models[nama]
    label = str(kelas[int(m.predict(x)[0])])
    h = {"model": TAMPIL.get(nama, nama), "label": label, "info": INFO[label], "terbaik": nama == terbaik,
         "proba": None, "catatan": None, "akurasi": None}
    if hasattr(m, "predict_proba"):
        p = m.predict_proba(x)[0]
    elif hasattr(m, "decision_function"):
        s = m.decision_function(x)[0]
        p = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
        h["catatan"] = "Skor relatif dari SVM, bukan peluang sebenarnya"
    else:
        p = None
    if p is not None:
        h["proba"] = [(str(k), round(float(v) * 100, 1)) for k, v in zip(kelas, p)]
    sub = (X_uji["umur"] - umur).abs().to_numpy() <= 6
    h["n"] = int(sub.sum())
    if h["n"] > 0:
        h["akurasi"] = round(float((m.predict(X_uji[sub]) == y_uji[sub]).mean()) * 100, 1)
    return h


def hasil_utama(info, sumber):
    st.markdown(f"""
    <div class='hasil-utama' style='background:{info["warna"]}'>
      <small>Hasil pemeriksaan ({sumber})</small>
      <h2>{info["judul"]}</h2>
      <div style='font-size:1.15rem'>{info["arti"]}</div>
      <div class='saran'><b>Saran:</b> {info["saran"]}</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Hasil ini bersifat perkiraan dan bukan pengganti pemeriksaan oleh bidan, petugas posyandu, atau dokter.")


def kartu_peluang(h):
    st.markdown(f"**{h['model']}**")
    if h["proba"]:
        for k, persen_val in h["proba"]:
            st.progress(min(max(persen_val / 100, 0.0), 1.0), text=f"{k}: {persen_val}%")
        if h["catatan"]:
            st.caption(h["catatan"])
    else:
        st.caption("Model ini tidak menghasilkan peluang.")


def metrik_akurasi(h, judul=None):
    nilai = f"{h['akurasi']}%" if h["akurasi"] is not None else "-"
    st.metric(judul or h["model"], nilai)


def heatmap(cm, judul, ukuran=(5.5, 4.2)):
    fig, ax = plt.subplots(figsize=ukuran)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=kelas, yticklabels=kelas)
    ax.set_title(judul); ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya")
    ax.tick_params(axis="x", rotation=30); ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    st.pyplot(fig)


# ---------- halaman satu metode ----------
def halaman_metode(nama):
    judul = TAMPIL.get(nama, nama)
    banner(f"{IKON.get(nama, '🔹')} {judul}", DESKRIPSI.get(nama, ""))

    st.subheader("Masukkan data anak")
    kirim, umur, x = form_input(nama)

    if kirim:
        h = prediksi(nama, x, umur)
        hasil_utama(h["info"], judul)
        k1, k2 = st.columns(2)
        with k1:
            metrik_akurasi(h, f"Akurasi {judul} untuk balita umur mirip")
            st.caption(f"Dihitung pada {h['n']} balita di data uji (umur {max(umur - 6, 0)}-{umur + 6} bulan)")
        with k2:
            kartu_peluang(h)


# ---------- halaman perbandingan ----------
def halaman_perbandingan():
    banner("📊 Perbandingan 3 Metode",
           "Masukkan data anak satu kali, lalu lihat hasil Decision Tree, SVM, dan Naïve Bayes berdampingan.")

    st.subheader("Masukkan data anak")
    kirim, umur, x = form_input("perbandingan")

    if kirim:
        hasil = [prediksi(nama, x, umur) for nama in models]
        utama = next(h for h in hasil if h["terbaik"])
        hasil_utama(utama["info"], f"model terbaik: {utama['model']}")

        hitung = pd.Series([h["label"] for h in hasil]).value_counts()
        st.markdown(f"**{hitung.iloc[0]} dari {len(hasil)} model sepakat: {hitung.index[0].upper()}**")
        for col, h in zip(st.columns(len(hasil)), hasil):
            col.markdown(f"<div class='kartu' style='background:{h['info']['warna']}'>"
                         f"{h['model']}{' ⭐' if h['terbaik'] else ''}<br>{h['label'].upper()}</div>",
                         unsafe_allow_html=True)
        st.caption("⭐ = model dengan Macro F1 tertinggi pada data uji.")

        st.subheader("Akurasi model untuk balita umur mirip")
        st.caption(f"Dihitung pada {hasil[0]['n']} balita di data uji dengan umur {max(umur - 6, 0)}-{umur + 6} bulan.")
        for col, h in zip(st.columns(len(hasil)), hasil):
            with col:
                metrik_akurasi(h)

        st.subheader("Peluang tiap kelas untuk input ini")
        for col, h in zip(st.columns(len(hasil)), hasil):
            with col:
                kartu_peluang(h)

    st.subheader("Perbandingan kinerja (data uji)")
    tabel = metrik.rename(index=lambda n: TAMPIL.get(n, n))
    st.dataframe(tabel, use_container_width=True)

    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, k in zip(axs, ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"]):
        sns.barplot(x=tabel.index, y=tabel[k], hue=tabel.index, palette="viridis", legend=False, ax=ax)
        ax.set_title(k); ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Confusion matrix")
    st.caption("Baris = status sebenarnya, kolom = hasil prediksi.")
    for col, (nama, cm) in zip(st.columns(len(cms)), cms.items()):
        with col:
            heatmap(cm, TAMPIL.get(nama, nama), ukuran=(4.6, 3.8))


# ---------- beranda ----------
def persen(v):
    return f"{v * 100:.2f}".replace(".", ",") + "%"


def angka(n):
    return f"{n:,}".replace(",", ".")


def seksi(judul, teks=""):
    st.markdown(f"<div class='seksi'><h2>{judul}</h2><p>{teks}</p></div>", unsafe_allow_html=True)


def kartu_info(warna, ikon, judul, teks):
    return f"<div class='info {warna}'><div class='ikon'>{ikon}</div><h4>{judul}</h4><p>{teks}</p></div>"


def halaman_beranda():
    nama_terbaik = TAMPIL.get(terbaik, terbaik)

    st.markdown(
        "<div class='hero'>"
        "<div class='hero-kiri'>"
        "<span class='lencana'>🍼 Mini Project Machine Learning</span>"
        "<h1>Deteksi Stunting Balita dengan <span class='sorot'>Machine Learning</span></h1>"
        "<p>Perbandingan tiga metode klasifikasi untuk membantu kader posyandu dan orang tua "
        "memantau pertumbuhan anak dari umur, jenis kelamin, dan tinggi badan.</p>"
        "<div class='chips'><span>🌳 Decision Tree</span><span>🎯 SVM</span><span>🎲 Naïve Bayes</span></div>"
        "</div>"
        "<div class='hero-kanan'>"
        "<div class='balon'>🍼</div>"
        "<div class='mock'><small>Contoh tampilan hasil</small>"
        "<div class='hasil'>✅ Normal</div>"
        "<small>Tinggi badan anak sesuai dengan umurnya.</small>"
        "<div class='garis'><div style='width:92%'></div></div></div>"
        "</div>"
        "</div>", unsafe_allow_html=True)

    tombol = st.columns([1.3, 1.3, 4])
    with tombol[0]:
        st.page_link(halaman_banding, label="Mulai Prediksi", icon="🚀")
    with tombol[1]:
        st.page_link(halaman_metode_list[0], label="Coba Satu Metode", icon="🔎")

    stat = [("🎯", persen(metrik.loc[terbaik, "Accuracy"]), f"Akurasi {nama_terbaik} (data uji)"),
            ("📈", f"{metrik.loc[terbaik, 'F1-Score (Macro)']:.4f}".replace(".", ","), f"Macro F1 {nama_terbaik}"),
            ("🗂️", angka(TOTAL_BERSIH), f"Data bersih (dari {angka(TOTAL_AWAL)} data awal)"),
            ("⚖️", str(len(models)), "Metode dibandingkan")]
    for col, (ikon, nilai, label) in zip(st.columns(len(stat)), stat):
        col.markdown(f"<div class='stat'>{ikon}<b>{nilai}</b><span>{label}</span></div>", unsafe_allow_html=True)

    seksi("Tentang Sistem", "Sistem deteksi stunting berbasis kecerdasan buatan untuk membantu identifikasi dini "
                            "masalah pertumbuhan pada balita")
    k = st.columns(3)
    k[0].markdown(kartu_info("biru", "⚖️", "Membandingkan 3 Metode",
        "Decision Tree, SVM, dan Naïve Bayes dilatih pada data yang sama dan dinilai dengan Macro F1 "
        "agar kelas yang jumlahnya sedikit tetap diperhitungkan."), unsafe_allow_html=True)
    k[1].markdown(kartu_info("hijau", "👩‍⚕️", "Mudah Digunakan",
        "Cukup isi umur, jenis kelamin, dan tinggi badan. Hasil ditampilkan dengan bahasa sederhana "
        "beserta saran untuk kader posyandu dan orang tua."), unsafe_allow_html=True)
    k[2].markdown(kartu_info("kuning", "🗂️", "Data yang Dipakai",
        f"Dataset Stunting Toddler (Balita) dari Kaggle. Sebanyak {angka(TOTAL_AWAL)} data "
        f"dibersihkan menjadi {angka(TOTAL_BERSIH)} data tanpa duplikat."), unsafe_allow_html=True)

    seksi("Arti Status Gizi", "Empat kategori hasil yang akan kamu lihat setelah melakukan prediksi")
    emoji = {"normal": "✅", "tinggi": "📈", "stunted": "⚠️", "severely stunted": "🚨"}
    for col, label in zip(st.columns(4), ["normal", "tinggi", "stunted", "severely stunted"]):
        i = INFO[label]
        col.markdown(f"<div class='status' style='background:{i['warna']}'><div class='emoji'>{emoji[label]}</div>"
                     f"<h4>{i['judul']}</h4><p>{i['arti']}</p></div>", unsafe_allow_html=True)

    seksi("Cara Kerja Sistem", "Dari data anak sampai hasil dan saran dalam empat langkah")
    langkah = [("Input Data", "Umur, jenis kelamin, dan tinggi badan"),
               ("Rekayasa Fitur", "Tinggi relatif terhadap umur: selisih_median dan z_tinggi"),
               ("Model", "Decision Tree, SVM, dan Naïve Bayes"),
               ("Hasil", "Status gizi, peluang, dan saran")]
    kolom = st.columns([3, 0.5, 3, 0.5, 3, 0.5, 3])
    for i, (judul, teks) in enumerate(langkah):
        kolom[i * 2].markdown(f"<div class='alur'><div class='no'>{i + 1}</div><b>{judul}</b><span>{teks}</span></div>",
                              unsafe_allow_html=True)
        if i < len(langkah) - 1:
            kolom[i * 2 + 1].markdown("<div class='panah'>→</div>", unsafe_allow_html=True)

    seksi("Hasil Sekilas", "Perbandingan Macro F1 ketiga metode pada data uji")
    urut = metrik["F1-Score (Macro)"].sort_values(ascending=False)
    baris = "".join(
        f"<div class='bar-baris'><span class='bar-nama'>{TAMPIL.get(n, n)}{' ⭐' if n == terbaik else ''}</span>"
        f"<div class='bar-lintasan'><div class='bar-isi' style='width:{v * 100:.1f}%'></div></div>"
        f"<span class='bar-nilai'>{v:.4f}</span></div>" for n, v in urut.items())
    st.markdown(f"<div class='kartu-bar'>{baris}</div>", unsafe_allow_html=True)
    st.caption("⭐ = model terbaik. Rincian lengkap ada di menu Perbandingan 3 Metode.")

    seksi("Teknologi yang Digunakan", "Tumpukan teknologi yang dipakai untuk membangun dan menjalankan sistem")
    t = st.columns(4)
    t[0].markdown(kartu_info("biru", "🧠", "Scikit-learn",
        "Pustaka machine learning untuk membangun pipeline, melatih tiga model, dan mengevaluasinya."),
        unsafe_allow_html=True)
    t[1].markdown(kartu_info("hijau", "🐍", "Python",
        "Bahasa pemrograman utama untuk pengembangan model dan aplikasi web."), unsafe_allow_html=True)
    t[2].markdown(kartu_info("ungu", "📊", "Pandas & NumPy",
        "Alat untuk memanipulasi dan menganalisis data antropometri balita secara efisien."), unsafe_allow_html=True)
    t[3].markdown(kartu_info("kuning", "🌐", "Streamlit",
        "Kerangka kerja untuk membuat antarmuka web interaktif langsung dari Python."), unsafe_allow_html=True)

    st.markdown("<div class='penutup'><h2>Siap mencoba?</h2>"
                "<p>Pilih satu metode, atau bandingkan ketiganya sekaligus.</p></div>", unsafe_allow_html=True)
    tujuan = [(p, p.title, p.icon) for p in halaman_metode_list] + [(halaman_banding, "Perbandingan 3 Metode", "📊")]
    for col, (halaman, judul, ikon) in zip(st.columns(len(tujuan)), tujuan):
        with col:
            st.page_link(halaman, label=judul, icon=ikon)


# ---------- menu samping ----------
def buat_halaman(nama):
    def halaman():
        halaman_metode(nama)
    halaman.__name__ = "halaman_" + nama.lower().replace(" ", "_")
    return halaman


halaman_beranda_p = st.Page(halaman_beranda, title="Beranda", icon="🏠", url_path="beranda", default=True)
halaman_metode_list = [
    st.Page(buat_halaman(n), title=TAMPIL.get(n, n), icon=IKON.get(n, "🔹"), url_path=n.lower().replace(" ", "-"))
    for n in models
]
halaman_banding = st.Page(halaman_perbandingan, title="Perbandingan 3 Metode", icon="📊", url_path="perbandingan")

menu = st.navigation({
    "Utama": [halaman_beranda_p],
    "Metode": halaman_metode_list,
    "Analisis": [halaman_banding],
})
st.sidebar.caption("Aplikasi ini untuk keperluan pembelajaran dan bukan pengganti pemeriksaan oleh tenaga kesehatan.")
menu.run()
