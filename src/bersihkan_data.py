"""Gabungkan semua gambar unik dari data/, lalu bagi ulang 70/15/15 ke data_bersih/.
Folder data/ asli tidak diubah."""
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "data", ROOT / "data_bersih"
if DST.exists():
    raise SystemExit("data_bersih sudah ada. Hapus dulu jika ingin mengulang.")

images = {}                # hash -> file
labels = defaultdict(set)  # hash -> kelas
for f in sorted(SRC.rglob("*")):
    if not f.is_file() or f.name == ".gitkeep":
        continue
    h = hashlib.md5(f.read_bytes()).hexdigest()
    images.setdefault(h, f)
    labels[h].add(f.parent.name)

per_class = defaultdict(list)
conflict = 0
for h, f in images.items():
    if len(labels[h]) > 1:  # gambar sama tetapi labelnya beda: buang
        conflict += 1
        continue
    per_class[f.parent.name].append((h, f))

rng = random.Random(42)
for kelas, items in sorted(per_class.items()):
    rng.shuffle(items)
    n = round(len(items) * 0.15)
    parts = {"test": items[:n], "valid": items[n:2 * n], "train": items[2 * n:]}
    for split, files in parts.items():
        out = DST / split / kelas
        out.mkdir(parents=True, exist_ok=True)
        for h, f in files:
            try:
                with Image.open(f) as im:
                    if im.format in ("JPEG", "PNG"):
                        ext = ".jpg" if im.format == "JPEG" else ".png"
                        shutil.copy2(f, out / (h + ext))
                    else:  # format lain yang menyamar: ubah ke JPEG
                        im.convert("RGB").save(out / (h + ".jpg"), quality=95)
            except Exception:
                print("Dilewati (rusak):", f)
    print(f"{kelas:35s}", {k: len(v) for k, v in parts.items()})
print("Gambar dibuang karena label bentrok:", conflict)
