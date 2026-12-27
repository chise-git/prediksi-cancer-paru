"""Menguji model yang tersimpan dan menulis model/metrik.json untuk ditampilkan aplikasi."""
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras

from train import FOLDER_MODEL, KELAS, SEED, buat_dataset, muat_data

df = muat_data()
_, sisa = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
_, test_df = train_test_split(sisa, test_size=0.50, stratify=sisa["label"], random_state=SEED)

model = keras.models.load_model(FOLDER_MODEL / "model_terbaik.keras")
y_pred = model.predict(buat_dataset(test_df), verbose=0).argmax(axis=1)
y_true = test_df["label"].values

opsi = dict(labels=[0, 1, 2], target_names=KELAS, zero_division=0)
metrik = {
    "akurasi_test": float(np.mean(y_pred == y_true)),
    "jumlah_test": int(len(y_true)),
    "laporan": classification_report(y_true, y_pred, output_dict=True, **opsi),
    "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
}
(FOLDER_MODEL / "metrik.json").write_text(json.dumps(metrik, indent=2), encoding="utf-8")
print(classification_report(y_true, y_pred, **opsi))
print("Confusion matrix:", metrik["confusion_matrix"])
print(f"Total gambar {len(df)} | Akurasi test: {metrik['akurasi_test']:.2%}")
