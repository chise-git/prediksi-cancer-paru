# Uji Coba
https://prediksi-cancer-paru-yes4noy2c2jswyexw727j7.streamlit.app/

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
