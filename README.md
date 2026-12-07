# CABE - Modul CNN (klasifikasi daun cabai)

## Setup (Windows, GTX 1070 Ti)
TensorFlow di Windows native hanya mendukung GPU sampai versi 2.10, jadi versinya dikunci.
1. Install driver NVIDIA terbaru, Miniconda, Git, dan VS Code.
2. Buka "Anaconda Prompt", masuk ke folder proyek (`cd lokasi\cabe-cnn`), lalu:
```
conda create -n cabe python=3.10 -y
conda activate cabe
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
Harus muncul 1 GPU. Jika `[]`, jangan lanjut training dulu.

## Dataset
Unduh https://www.kaggle.com/datasets/ravindubandara3002/chilli-plant-diseases-dataset
Ekstrak sehingga bentuknya: `data/train/<kelas>/`, `data/valid/<kelas>/` (atau `val`), `data/test/<kelas>/`.

## Urutan menjalankan
| Perintah | Fungsi | Hasil |
|---|---|---|
| `python src/cek_data.py` | cek jumlah, file rusak, duplikat | tampil di terminal |
| `python src/train.py` | latih model (butuh internet sekali untuk bobot ImageNet) | `models/`, `outputs/grafik_training.png` |
| `python src/evaluate.py` | uji dengan data test | report dan confusion matrix |
| `python src/predict.py foto.jpg` | uji satu foto | kelas dan confidence |
| `python src/extract_features.py` | fitur untuk K-Means | `outputs/fitur_*.npz` |

## Cara kerja
- CNN memakai filter untuk mengenali pola: tepi, lalu tekstur, lalu bentuk bercak.
- "Dari nol" di sini berarti proyek dari nol. Modelnya **transfer learning**: MobileNetV2 sudah belajar pola dasar dari ImageNet, kita latih untuk 8 kelas cabai.
- Alur: gambar 224x224 -> augmentasi (hanya saat training) -> normalisasi -> MobileNetV2 -> 1280 fitur -> softmax 8 kelas.
- Tahap 1 melatih lapisan akhir saja. Tahap 2 (fine-tuning) membuka 30 lapisan terakhir dengan learning rate kecil.
- Train untuk belajar, valid untuk memilih model terbaik, test hanya untuk nilai akhir.
- Accuracy = porsi benar. Precision = dari yang ditebak kelas X, berapa yang benar. Recall = dari semua X asli, berapa yang ketemu. F1 = gabungan keduanya.

## Lanjutan untuk anggota lain
**K-Means:** jalankan `extract_features.py`, lalu
```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
d = np.load("outputs/fitur_train.npz")
km = KMeans(n_clusters=8, n_init=10, random_state=42).fit(normalize(d["fitur"]))
```
Angka 8 hanya awal; bandingkan beberapa k dengan silhouette score. Fitur ini sudah dipengaruhi label saat fine-tuning, jadi sebutkan itu di laporan.

**Fuzzy:** CNN memberi `kelas` dan `confidence`, **bukan** tingkat keparahan. Confidence jangan dipakai sebagai keparahan. Persentase area rusak perlu dihitung terpisah (misalnya segmentasi warna).

**Backend:** `from predict import analyze` (folder `src` harus ada di path Python), lalu `analyze("foto.jpg")`. Untuk dikirim sebagai JSON, buang atau `.tolist()` kunci `fitur`.

## Upload ke GitHub
Buat repo kosong di GitHub, lalu:
```
git init
git add .
git commit -m "Modul CNN"
git branch -M main
git remote add origin https://github.com/USERNAME/cabe-cnn.git
git push -u origin main
```
Dataset tidak ikut diupload. Setelah training, commit lagi agar `models/` ikut.
