"""Simpan fitur CNN semua gambar untuk K-Means -> outputs/fitur_<split>.npz"""
import json
import numpy as np
import tensorflow as tf
from config import *

classes = json.loads(CLASS_PATH.read_text())
model = tf.keras.models.load_model(str(MODEL_PATH))
extractor = tf.keras.Model(model.input, model.get_layer("fitur").output)
for split in ["train", "valid", "test"]:
    ds = load(split, classes=classes)
    paths = ds.file_paths
    feats, labels = [], []
    for img, lbl in ds:
        feats.append(extractor.predict(img, verbose=0))
        labels.append(lbl.numpy())
    np.savez(OUT / f"fitur_{split}.npz", fitur=np.concatenate(feats), label=np.concatenate(labels),
             path=np.array([str(Path(p).relative_to(DATA)) for p in paths]), kelas=np.array(classes))
    print(split, len(paths), "gambar selesai")
