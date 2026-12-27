# Klasifikasi CT Scan Paru

Aplikasi Streamlit dengan CNN (TensorFlow/Keras) untuk mengelompokkan citra CT scan paru menjadi **Benign**, **Malignant**, atau **Normal**.

> **Proyek pembelajaran, bukan alat diagnosis.** Jangan dipakai untuk mengambil keputusan medis.

## Hasil pada data uji (159 citra)

| Kelas | Precision | Recall | Jumlah |
|---|---|---|---|
| Benign | 59% | 81% | 16 |
| Malignant | 100% | 98% | 82 |
| Normal | 91% | 85% | 61 |

Akurasi: **91,19%** dengan transfer learning EfficientNetB0 (CNN awal: 67,92%).

Dataset berisi beberapa irisan CT dari pasien yang sama, dan irisan itu bisa tersebar di data latih dan data uji. Akurasi pada pasien baru cenderung lebih rendah dari angka di atas.

## Menjalankan secara lokal

Butuh Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
2. Pilih **Create app**, lalu repo ini, branch `main`, file `app.py`.
3. Di **Advanced settings**, pilih Python **3.12**.
4. Klik **Deploy**.

## Melatih ulang

Buka [perbaikan_colab.ipynb di Colab](https://colab.research.google.com/github/chise-git/prediksi-cancer-paru/blob/main/perbaikan_colab.ipynb), pilih GPU T4, lalu **Run all**. Salin `model_terbaik.keras` dan `metrik.json` hasilnya ke folder `model/`.

`train.py` berisi CNN awal dan disimpan sebagai pembanding.

## Data

[IQ-OTH/NCCD Lung Cancer Dataset](https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset) (Kaggle). Citra duplikat dibuang, tersisa 1054.
