# %% [markdown]
# # Perbaikan model CT scan paru (transfer learning EfficientNetB0)
# Di Colab: **Runtime > Change runtime type > T4 GPU**, lalu **Runtime > Run all**.
# Di akhir, `model_terbaik.keras` dan `metrik.json` terunduh otomatis.
#
# Pembagian data sama dengan notebook lama (SEED 42), jadi hasilnya bisa dibandingkan.
#
# **Batasan:** dataset ini berisi beberapa irisan CT dari pasien yang sama, dan irisan itu bisa
# tersebar di data latih dan data uji. Akurasi uji cenderung lebih tinggi daripada akurasi pada
# pasien baru.

# %%
import hashlib
import json
from pathlib import Path

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.utils.set_random_seed(SEED)
IMG_SIZE = 224
BATCH_SIZE = 16
KELAS = ["Benign", "Malignant", "Normal"]
print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "tidak aktif")

# %% [markdown]
# ## Data

# %%
path = Path(kagglehub.dataset_download("hamdallak/the-iqothnccd-lung-cancer-dataset"))


def tebak_kelas(nama_folder):
    n = nama_folder.lower()
    if "test" in n: return None
    if "bengin" in n or "benign" in n: return "Benign"
    if "malignant" in n: return "Malignant"
    if "normal" in n: return "Normal"
    return None


data, hash_terlihat = [], set()
for f in sorted(path.rglob("*")):
    if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}: continue
    kelas = tebak_kelas(f.parent.name)
    if kelas is None: continue
    h = hashlib.md5(f.read_bytes()).hexdigest()
    if h in hash_terlihat: continue
    hash_terlihat.add(h)
    data.append((str(f), kelas))

df = pd.DataFrame(data, columns=["file", "kelas"])
df["label"] = df["kelas"].map({k: i for i, k in enumerate(KELAS)})
train_df, sisa = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(sisa, test_size=0.50, stratify=sisa["label"], random_state=SEED)
print(f"Total {len(df)} | Train {len(train_df)} | Validasi {len(val_df)} | Test {len(test_df)}")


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
])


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


train_ds = buat_dataset(train_df, latih=True)
val_ds = buat_dataset(val_df)
test_ds = buat_dataset(test_df)

n = train_df["label"].value_counts()
class_weight = {i: len(train_df) / (3 * n[i]) for i in range(3)}

# %% [markdown]
# ## Model
# Input tetap grayscale 224x224 bernilai 0-1 (sama dengan aplikasi). Penyesuaian untuk
# EfficientNet (0-255, 3 kanal) dilakukan di dalam model.

# %%
dasar = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                          input_shape=(IMG_SIZE, IMG_SIZE, 3))
dasar.trainable = False

inputs = keras.Input((IMG_SIZE, IMG_SIZE, 1))
x = layers.Rescaling(255.0)(inputs)
x = layers.Concatenate()([x, x, x])
x = dasar(x, training=False)  # BatchNorm tetap memakai statistik ImageNet
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(3, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="efficientnet_kanker_paru")

simpan = keras.callbacks.ModelCheckpoint("checkpoint.keras", monitor="val_loss",
                                         save_best_only=True)


def latih(learning_rate, epochs):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
              verbose=2, callbacks=[
                  simpan,
                  keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=8),
              ])


# %% [markdown]
# ## Tahap 1: latih lapisan klasifikasi saja

# %%
latih(1e-3, 15)

# %% [markdown]
# ## Tahap 2: fine-tuning seluruh jaringan dengan learning rate kecil

# %%
model = keras.models.load_model("checkpoint.keras")
dasar = next(l for l in model.layers if isinstance(l, keras.Model))
dasar.trainable = True  # BatchNorm tetap mode inferensi karena training=False di atas
latih(1e-4, 30)

# %% [markdown]
# ## Evaluasi pada data uji

# %%
model = keras.models.load_model("checkpoint.keras", compile=False)
model.save("model_terbaik.keras")  # tanpa status optimizer, ukurannya lebih kecil

y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
y_true = test_df["label"].values
opsi = dict(labels=[0, 1, 2], target_names=KELAS, zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
metrik = {
    "akurasi_test": float(np.mean(y_pred == y_true)),
    "jumlah_test": int(len(y_true)),
    "laporan": classification_report(y_true, y_pred, output_dict=True, **opsi),
    "confusion_matrix": cm.tolist(),
}
Path("metrik.json").write_text(json.dumps(metrik, indent=2), encoding="utf-8")
print(classification_report(y_true, y_pred, **opsi))
print("Confusion matrix:", cm.tolist())
print(f"Akurasi test: {metrik['akurasi_test']:.2%}")
ConfusionMatrixDisplay(cm, display_labels=KELAS).plot(cmap="Blues")
plt.show()

# %% [markdown]
# ## Unduh hasil

# %%
try:
    from google.colab import files
    files.download("model_terbaik.keras")
    files.download("metrik.json")
except ImportError:
    print("Bukan di Colab: berkas ada di folder kerja.")
