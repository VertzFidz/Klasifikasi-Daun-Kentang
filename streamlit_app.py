import streamlit as st
st.set_page_config(page_title="Klasifikasi Penyakit Daun Kentang", layout="centered")

import tensorflow as tf
import numpy as np
from PIL import Image
import os
from keras.models import load_model

# =========== konfigurasi ============
IMG_SIZE = (224, 224)
MODEL_FILENAME = "model.h5"

# mapping kelas -> info
CLASS_INFOS = {
    "Early_Blight": {
        "name": "Early Blight",
        "desc": "Penyakit jamur yang menyebabkan bercak kecoklatan di daun.",
        "treatment": "Cabut daun terinfeksi, gunakan fungisida, rotasi tanaman."
    },
    "Late_Blight": {
        "name": "Late Blight",
        "desc": "Penyakit serius yang menyebabkan busuk pada daun dan buah.",
        "treatment": "Buang daun terinfeksi, gunakan fungisida sistemik."
    },
    "Healthy": {
        "name": "Healthy",
        "desc": "Tanaman tampak sehat tanpa tanda penyakit.",
        "treatment": "Pertahankan praktik budidaya baik."
    },
    "Non_Daun": {
        "name": "Non Daun",
        "desc": "Gambar bukan daun kentang.",
        "treatment": "Gunakan foto yang fokus pada daun."
    }
}

CLASS_NAMES = ['Early_Blight', 'Healthy', 'Late_Blight', 'Non_Daun']


# =========== cache decorator ============
if hasattr(st, "cache_resource"):
    cache_deco = st.cache_resource
elif hasattr(st, "experimental_singleton"):
    cache_deco = st.experimental_singleton
else:
    def _make_cache(func):
        return st.cache(allow_output_mutation=True)(func)
    cache_deco = _make_cache

# =========== model loader ============
@cache_deco
def load_model_safe(path):
    return load_model(path, compile=False)

def try_load_model_default():
    if os.path.exists(MODEL_FILENAME):
        try:
            return load_model_safe(MODEL_FILENAME)
        except:
            st.error("Gagal memuat model. Upload file .h5.")
            return None
    return None

# tidak ada model = load_model_safe('model.h5') di sini
model = try_load_model_default()

# =========== preprocessing ============
def preprocess_for_model(pil_img, method="efficientnet"):
    img = pil_img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32")
    if method == "efficientnet":
        arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    else:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)

# =========== UI layout ============
st.title("Klasifikasi Penyakit Daun Kentang")

page = st.selectbox("Pilih halaman", ["Beranda", "Informasi Web", "Klasifikasi"])

# jika model belum ada, tampilkan uploader
if model is None:
    st.info("Model tidak ditemukan. Upload file model (.h5).")
    uploaded_model = st.file_uploader("Upload model (.h5)", type=["h5"])
    if uploaded_model is not None:
        with open(MODEL_FILENAME, "wb") as f:
            f.write(uploaded_model.getbuffer())
        try:
            model = load_model_safe(MODEL_FILENAME)
            st.success("Model berhasil dimuat.")
        except:
            st.error("File model tidak valid.")

# ============== HALAMAN ==============
if page == "Beranda":
    st.header("Beranda")

    st.image("logo.jpg", caption="Klasifikasi Penyakit Daun Kentang")

    st.write("Aplikasi ini membantu Anda mengenali penyakit daun kentang dari gambar.")
    st.write("Anda bisa mengambil foto daun atau mengunggah foto untuk dianalisis.")
    st.write("Model dibuat dari dataset citra penyakit daun kentang yang sudah melalui proses pelabelan dan pelatihan.")


elif page == "Informasi Web":
    st.header("Informasi Web")

    st.subheader("Jenis Penyakit")
    for key, info in CLASS_INFOS.items():
        st.write("Nama:", info["name"])
        st.write("Keterangan:", info["desc"])
        st.write("Penanganan:", info["treatment"])
        st.write("---")

    st.subheader("Informasi Dataset")
    st.write("Dataset berisi empat kelas:")
    st.write("- Daun sehat")
    st.write("- Early Blight")
    st.write("- Late Blight")
    st.write("- Non daun untuk menghindari prediksi salah")
    st.write("Dataset sudah melalui proses resize dan normalisasi.")
    st.write("---")

    st.subheader("Informasi Model")
    st.write("Model memakai arsitektur CNN dengan ukuran input 224x224.")
    st.write("Pelatihan memakai data train dan validation yang seimbang.")
    st.write("Model disimpan dalam format H5 dan dipanggil saat aplikasi berjalan.")


else:
    st.header("Klasifikasi")
    st.write("Pilih input menggunakan tombol switch.")

    if "input_mode" not in st.session_state:
        st.session_state.input_mode = "upload"

    if st.button("Switch: Upload / Kamera"):
        st.session_state.input_mode = "camera" if st.session_state.input_mode == "upload" else "upload"

    st.write(f"Mode saat ini: **{st.session_state.input_mode.upper()}**")

        # gunakan metode preprocessing tetap (hapus pilihan user)
    preprocess_method = "efficientnet"  # tetap gunakan efficientnet preprocessing

    img = None

    if st.session_state.input_mode == "upload":
        uploaded = st.file_uploader("Pilih gambar (jpg/png)", type=["jpg", "jpeg", "png"])
        if uploaded:
            try:
                img = Image.open(uploaded).convert("RGB")
                st.image(img, caption="Gambar terpilih", use_column_width=True)
            except Exception:
                st.error("File gambar tidak valid.")
    else:
        cam = st.camera_input("Ambil foto")
        if cam:
            try:
                img = Image.open(cam).convert("RGB")
                st.image(img, caption="Gambar kamera", use_column_width=True)
            except Exception:
                st.error("Gagal membaca gambar kamera.")

    pred_disabled = (img is None) or (model is None)

    if st.button("Prediksi", disabled=pred_disabled):
        if img is None:
            st.warning("Masukkan gambar terlebih dahulu.")
        elif model is None:
            st.error("Model belum dimuat.")
        else:
            with st.spinner("Memproses..."):
                try:
                    x = preprocess_for_model(img, preprocess_method)
                    preds = model.predict(x)[0]
                    idx = int(np.argmax(preds))

                    # pakai urutan kelas yang sama seperti saat training
                    class_names = CLASS_NAMES
                    pred_label = class_names[idx]
                    conf = float(preds[idx])
                    info = CLASS_INFOS[pred_label]

                    st.success(f"Hasil: {info['name']}")
                    st.write(f"Keyakinan: **{conf:.2%}**")
                    st.subheader("Deskripsi")
                    st.write(info["desc"])
                    st.subheader("Saran Penanganan")
                    st.write(info["treatment"])
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat prediksi: {e}")


