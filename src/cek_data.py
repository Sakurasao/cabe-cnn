"""Hitung gambar per kelas, cari file rusak dan duplikat (indikasi data leakage)."""
import hashlib
from collections import defaultdict
from PIL import Image
from config import DATA

seen = defaultdict(list)
count = defaultdict(int)
for f in DATA.rglob("*"):
    if f.is_dir() or f.name == ".gitkeep":
        continue
    try:
        with Image.open(f) as im:
            im.verify()
    except Exception:
        print("RUSAK / bukan gambar:", f)
        continue
    count[str(f.parent.relative_to(DATA))] += 1
    seen[hashlib.md5(f.read_bytes()).hexdigest()].append(f.relative_to(DATA))

for k in sorted(count):
    print(f"{k:45s} {count[k]}")
dup = [v for v in seen.values() if len(v) > 1]
cross = [v for v in dup if len({p.parts[0] for p in v}) > 1]
print(f"\nGrup duplikat: {len(dup)} | lintas train/valid/test: {len(cross)}")
for v in cross[:10]:
    print([str(p) for p in v])
