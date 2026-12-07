from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, OUT = ROOT / "data_bersih", ROOT / "models", ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
MODEL_PATH = MODELS / "cabe_cnn.h5"
CLASS_PATH = MODELS / "classes.json"
IMG = (224, 224)
BATCH = 32  # turunkan ke 16 jika GPU kehabisan memori
SEED = 42

def split_dir(*names):
    for n in names:
        for p in DATA.iterdir():
            if p.is_dir() and p.name.lower() == n:
                return p
    raise FileNotFoundError(f"Folder {names} tidak ada di {DATA}")

def load(split, shuffle=False, classes=None):
    names = {"train": ("train",), "valid": ("valid", "val", "validation"), "test": ("test",)}
    return tf.keras.utils.image_dataset_from_directory(
        split_dir(*names[split]), image_size=IMG, batch_size=BATCH,
        label_mode="int", shuffle=shuffle, seed=SEED, class_names=classes)
