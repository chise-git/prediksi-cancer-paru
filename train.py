"""CNN awal dari notebook Colab (akurasi test 67,92%). Aplikasi memakai model dari perbaikan_colab.py."""
import hashlib
import json
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
TARGET_AKURASI = 0.95
KELAS = ["Benign", "Malignant", "Normal"]
EKSTENSI = {".jpg", ".jpeg", ".png"}
FOLDER_MODEL = Path(__file__).parent / "model"


def tebak_kelas(nama_folder):
    n = nama_folder.lower()
    if "test" in n:
        return None
    if "bengin" in n or "benign" in n:  # folder asli tertulis "Bengin"
        return "Benign"
    if "malignant" in n:
        return "Malignant"
    if "normal" in n:
        return "Normal"
    return None


def muat_data():
    path = Path(kagglehub.dataset_download("hamdallak/the-iqothnccd-lung-cancer-dataset"))
    data, hash_terlihat = [], set()
    for f in sorted(path.rglob("*")):
        if f.suffix.lower() not in EKSTENSI:
            continue
        kelas = tebak_kelas(f.parent.name)
        if kelas is None:
            continue
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in hash_terlihat:  # buang file yang persis sama
            continue
        hash_terlihat.add(h)
        data.append((str(f), kelas))
    df = pd.DataFrame(data, columns=["file", "kelas"])
    assert df["kelas"].nunique() == 3, f"Folder kelas tidak lengkap: {path}"
    df["label"] = df["kelas"].map({k: i for i, k in enumerate(KELAS)})
    return df


def baca_gambar(file):
    img = tf.io.decode_image(tf.io.read_file(file), channels=1, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img.set_shape((IMG_SIZE, IMG_SIZE, 1))
    return img / 255.0


augmentasi = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.03, fill_mode="constant"),
    layers.RandomZoom(0.1, fill_mode="constant"),
    layers.RandomTranslation(0.05, 0.05, fill_mode="constant"),
], name="augmentasi")


def buat_dataset(d, latih=False):
    ds = tf.data.Dataset.from_tensor_slices((d["file"].values.astype(str), d["label"].values))
    ds = ds.map(lambda f, y: (baca_gambar(f), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if latih:
        ds = ds.shuffle(len(d), seed=SEED)
    ds = ds.batch(BATCH_SIZE)
    if latih:
        ds = ds.map(lambda x, y: (augmentasi(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def blok_conv(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    return layers.MaxPooling2D()(x)


def buat_model():
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 1))
    x = inputs
    for filters in [32, 64, 128, 256]:
        x = blok_conv(x, filters)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(3, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="cnn_kanker_paru")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class StopTarget(keras.callbacks.Callback):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_accuracy"] >= self.target:
            self.model.stop_training = True


def main():
    FOLDER_MODEL.mkdir(exist_ok=True)
    berkas_model = FOLDER_MODEL / "model_cnn_awal.keras"

    df = muat_data()
    train_df, sisa = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(sisa, test_size=0.50, stratify=sisa["label"],
                                       random_state=SEED)
    print(f"Total {len(df)} | Train {len(train_df)} | Validasi {len(val_df)} | Test {len(test_df)}")

    n = train_df["label"].value_counts()
    class_weight = {i: len(train_df) / (3 * n[i]) for i in range(3)}

    model = buat_model()
    history = model.fit(
        buat_dataset(train_df, latih=True),
        validation_data=buat_dataset(val_df),
        epochs=EPOCHS,
        class_weight=class_weight,
        verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(str(berkas_model), monitor="val_accuracy",
                                            mode="max", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                                              verbose=1),
            StopTarget(TARGET_AKURASI),
        ],
    )

    model = keras.models.load_model(berkas_model)  # pakai bobot terbaik
    y_pred = model.predict(buat_dataset(test_df), verbose=0).argmax(axis=1)
    y_true = test_df["label"].values

    metrik = {
        "akurasi_validasi_terbaik": float(max(history.history["val_accuracy"])),
        "akurasi_test": float(np.mean(y_pred == y_true)),
        "jumlah_test": int(len(y_true)),
        "laporan": classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=KELAS,
                                         zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
    (FOLDER_MODEL / "metrik_cnn_awal.json").write_text(json.dumps(metrik, indent=2), encoding="utf-8")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=KELAS,
                                zero_division=0))
    print("Confusion matrix:", metrik["confusion_matrix"])
    print(f"Akurasi test: {metrik['akurasi_test']:.2%}")


if __name__ == "__main__":
    main()
