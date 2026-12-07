"""Dipakai anggota lain: from predict import analyze"""
import json
import sys
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from config import *

classes = json.loads(CLASS_PATH.read_text())
model = tf.keras.models.load_model(str(MODEL_PATH))
dual = tf.keras.Model(model.input, [model.output, model.get_layer("fitur").output])

def analyze(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    x = tf.image.resize(np.array(img), IMG)[None]
    prob, feat = dual.predict(x, verbose=0)
    i = int(prob[0].argmax())
    return {"kelas": classes[i], "confidence": float(prob[0][i]),
            "probabilitas": dict(zip(classes, prob[0].tolist())),
            "fitur": feat[0]}

if __name__ == "__main__":
    r = analyze(sys.argv[1])
    print(r["kelas"], f"{r['confidence']:.2%}")
