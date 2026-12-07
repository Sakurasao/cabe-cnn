import json
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers
from config import *

tf.keras.utils.set_random_seed(SEED)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
print("GPU:", tf.config.list_physical_devices("GPU"))

train = load("train", shuffle=True)
classes = train.class_names
valid = load("valid", classes=classes)
CLASS_PATH.write_text(json.dumps(classes, indent=2))

# bobot kelas: kelas yang gambarnya sedikit diberi bobot lebih besar
y = np.concatenate([lbl.numpy() for _, lbl in train])
n = np.bincount(y, minlength=len(classes))
weights = {i: len(y) / (len(classes) * c) for i, c in enumerate(n)}

base = tf.keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=IMG + (3,))
x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.1)(x)
x = layers.RandomZoom(0.1)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # piksel 0..255 -> -1..1
x = base(x, training=False)
x = layers.GlobalAveragePooling2D(name="fitur")(x)  # 1280 angka, dipakai K-Means
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
]

def fit(lr, epochs, start=0):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model.fit(train, validation_data=valid, epochs=epochs, initial_epoch=start,
                     class_weight=weights, callbacks=callbacks)

# Tahap 1: latih hanya lapisan klasifikasi
h1 = fit(1e-3, 15)
# Tahap 2: fine-tuning 30 lapisan terakhir MobileNetV2
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
done = len(h1.history["loss"])
callbacks[0].best = min(h1.history["val_loss"])
h2 = fit(1e-5, done + 15, done)

plt.figure(figsize=(10, 4))
for i, key in enumerate(["accuracy", "loss"], 1):
    plt.subplot(1, 2, i)
    plt.plot(h1.history[key] + h2.history[key], label="train")
    plt.plot(h1.history["val_" + key] + h2.history["val_" + key], label="valid")
    plt.axvline(done - 0.5, ls="--", c="gray")
    plt.title(key)
    plt.legend()
plt.tight_layout()
plt.savefig(OUT / "grafik_training.png", dpi=150)
print("Model terbaik disimpan di", MODEL_PATH)
