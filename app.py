import os
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_performance_terbaik.pth")

FITUR = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]

st.set_page_config(page_title="Prediksi Performance Index", page_icon="🎓", layout="centered")


@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def prediksi(model, df):
    hasil = model.predict(df[FITUR])
    return hasil.clip(10, 100)  # rentang Performance Index pada dataset


st.title("🎓 Prediksi Performance Index Siswa")
st.caption("Model: Linear Regression (pipeline scikit-learn) hasil tugas besar part 2")

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
else:
    st.error("File model_performance_terbaik.pth tidak ditemukan di folder aplikasi.")
    up = st.file_uploader("Atau unggah file model (.pth) di sini", type=["pth"])
    if up is None:
        st.stop()
    model = pickle.load(up)

tab1, tab2 = st.tabs(["Prediksi Satu Siswa", "Prediksi dari CSV"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        jam_belajar = st.slider("Jam belajar per hari (Hours Studied)", 1, 9, 5)
        nilai_lalu = st.slider("Nilai sebelumnya (Previous Scores)", 40, 99, 70)
        ekskul = st.radio("Ikut kegiatan ekstrakurikuler?", ["Yes", "No"], format_func=lambda x: "Ya" if x == "Yes" else "Tidak", horizontal=True)
    with c2:
        tidur = st.slider("Jam tidur per hari (Sleep Hours)", 4, 9, 7)
        latihan = st.slider("Jumlah latihan soal (Sample Question Papers)", 0, 9, 5)

    if st.button("Prediksi", type="primary"):
        data = pd.DataFrame(
            [[jam_belajar, nilai_lalu, ekskul, tidur, latihan]], columns=FITUR
        )
        hasil = float(prediksi(model, data)[0])
        st.metric("Prediksi Performance Index", f"{hasil:.2f}")
        st.progress(min(max(hasil / 100, 0.0), 1.0))

with tab2:
    st.write("Unggah file CSV dengan kolom: " + ", ".join(FITUR))
    f = st.file_uploader("Pilih file CSV", type=["csv"], key="csv")
    if f is not None:
        df = pd.read_csv(f)
        kurang = [c for c in FITUR if c not in df.columns]
        if kurang:
            st.error(f"Kolom tidak ditemukan: {kurang}")
        else:
            df["Predicted Performance Index"] = prediksi(model, df).round(2)
            st.dataframe(df)
            st.download_button(
                "Unduh hasil (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                "hasil_prediksi.csv",
                "text/csv",
            )