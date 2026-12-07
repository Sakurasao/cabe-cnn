import json
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from config import *

classes = json.loads(CLASS_PATH.read_text())
model = tf.keras.models.load_model(str(MODEL_PATH))
y_true, y_pred = [], []
for img, lbl in load("test", classes=classes):
    y_true.extend(lbl.numpy())
    y_pred.extend(np.argmax(model.predict(img, verbose=0), axis=1))

ids = list(range(len(classes)))
report = classification_report(y_true, y_pred, labels=ids, target_names=classes, digits=4, zero_division=0)
print(report)
(OUT / "classification_report.txt").write_text(report)
fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=ids), display_labels=classes).plot(
    ax=ax, xticks_rotation=45, colorbar=False)
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
