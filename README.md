# Klasifikasi CT Scan Paru

Aplikasi Streamlit dengan CNN (TensorFlow/Keras) untuk mengelompokkan citra CT scan paru menjadi **Benign**, **Malignant**, atau **Normal**.

> **Proyek pembelajaran, bukan alat diagnosis.** Jangan dipakai untuk mengambil keputusan medis.

## Hasil pada data uji (159 citra)

| Kelas | Precision | Recall | Jumlah |
|---|---|---|---|
| Benign | 27% | 100% | 16 |
| Malignant | 91% | 99% | 82 |
| Normal | 100% | 18% | 61 |

Akurasi: **67,92%** (target awal 95% belum tercapai). Sebagian besar citra Normal (42 dari 61) diprediksi sebagai Benign.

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

## Melatih dan menguji ulang

```bash
pip install -r requirements.txt scikit-learn kagglehub
python train.py     # menimpa model/model_terbaik.keras
python evaluate.py  # memperbarui model/metrik.json
```

Model yang disertakan di repo ini dilatih di Google Colab. Hasil latih ulang bisa berbeda.

## Data

[IQ-OTH/NCCD Lung Cancer Dataset](https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset) (Kaggle). Citra duplikat dibuang, tersisa 1054.
