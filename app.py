"""Aplikasi Streamlit: klasifikasi citra CT scan paru."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

KELAS = ["Benign", "Malignant", "Normal"]
KETERANGAN = {"Benign": "Benign (jinak)", "Malignant": "Malignant (ganas)", "Normal": "Normal"}
IMG_SIZE = 224
FOLDER_MODEL = Path(__file__).parent / "model"

st.set_page_config(page_title="Klasifikasi CT Scan Paru", page_icon="🫁")


@st.cache_resource
def muat_model():
    return tf.keras.models.load_model(FOLDER_MODEL / "model_terbaik.keras")


@st.cache_data
def muat_metrik():
    return json.loads((FOLDER_MODEL / "metrik.json").read_text(encoding="utf-8"))


def siapkan(gambar):
    """Sama seperti di notebook: grayscale, resize bilinear 224x224, skala 0-1."""
    abu = np.asarray(gambar.convert("L"))[..., None]
    return (tf.image.resize(abu, (IMG_SIZE, IMG_SIZE)) / 255.0).numpy()


metrik = muat_metrik()
laporan = metrik["laporan"]

st.title("Klasifikasi CT Scan Paru")
st.warning(
    "**Proyek pembelajaran, bukan alat diagnosis.** "
    f"Akurasi pada data uji hanya {metrik['akurasi_test']:.0%}, dan hasilnya bisa salah. "
    "Untuk pemeriksaan kesehatan, hubungi dokter."
)

berkas = st.file_uploader("Unggah citra CT scan paru", type=["jpg", "jpeg", "png", "webp"])

if berkas is not None:
    try:
        gambar = ImageOps.exif_transpose(Image.open(berkas))
        x = siapkan(gambar)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Berkas tidak bisa dibaca sebagai gambar.")
        st.stop()

    p = muat_model().predict(x[None], verbose=0)[0]
    hasil = KELAS[int(p.argmax())]

    kiri, kanan = st.columns(2)
    kiri.image(x[..., 0], caption="Citra yang dibaca model", clamp=True, width="stretch")
    with kanan:
        st.subheader(f"Prediksi: {KETERANGAN[hasil]}")
        for nama, nilai in zip(KELAS, p):
            st.progress(float(nilai), text=f"{KETERANGAN[nama]}: {nilai:.1%}")
    st.caption(
        "Model hanya mengenal tiga kelas ini. Gambar apa pun, termasuk yang bukan CT scan, "
        "tetap akan dimasukkan ke salah satunya."
    )

with st.expander("Seberapa akurat model ini?"):
    st.write(f"Diuji pada {metrik['jumlah_test']} citra yang tidak dipakai untuk melatih.")
    st.table(pd.DataFrame(
        [{"Kelas": KETERANGAN[k],
          "Precision": f"{laporan[k]['precision']:.0%}",
          "Recall": f"{laporan[k]['recall']:.0%}",
          "Jumlah": int(laporan[k]["support"])} for k in KELAS]
    ).set_index("Kelas"))
    st.write("Confusion matrix (baris: sebenarnya, kolom: prediksi)")
    st.table(pd.DataFrame(metrik["confusion_matrix"], index=KELAS, columns=KELAS))

st.caption("Data: IQ-OTH/NCCD Lung Cancer Dataset (Kaggle).")
