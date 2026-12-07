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

## Dataset
Unduh https://www.kaggle.com/datasets/ravindubandara3002/chilli-plant-diseases-dataset
Ekstrak sehingga bentuknya: `data/train/<kelas>/`, `data/valid/<kelas>/` (atau `val`), `data/test/<kelas>/`.

Setelah itu **wajib** jalankan `python src/bersihkan_data.py`. Dataset asli mengandung gambar duplikat lintas split, dan semua script membaca hasil bersihnya di `data_bersih/`.

Model terlatih ada di `models/`. Jika `cabe_cnn.h5` dan `classes.json` tersedia, tidak perlu training ulang.

## Urutan menjalankan
| Perintah | Fungsi | Hasil |
|---|---|---|
| `python src/bersihkan_data.py` | buang duplikat, bagi ulang 70/15/15 (cukup sekali) | `data_bersih/` |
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
<<<<<<< HEAD

## Hasil
Akurasi test 96,7% (908 gambar), macro F1 0,959. Belum diuji dengan foto dari luar dataset.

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

---

## Run Alternative Google Colab
Untuk laptop yang tidak kuat menjalankan secara lokal. Bagian Setup Windows di atas tidak perlu diikuti.

**Persiapan:** minta file `data_bersih.zip` (hasil pembagian data yang dipakai melatih model), lalu taruh di **My Drive**. Jangan membuat split sendiri di Colab, karena hasilnya bisa berbeda dan gambar training bisa masuk ke data test.

1. Buka https://colab.research.google.com lalu pilih **New notebook**.
2. Pilih **Runtime > Change runtime type > T4 GPU > Save** (ketersediaan GPU gratis tidak selalu terjamin).
3. Jalankan tiap blok di bawah pada sel terpisah, berurutan.

Ambil kode:
```
!git clone https://github.com/Sakurasao/cabe-cnn.git
%cd cabe-cnn
```
Ambil data:
```
from google.colab import drive
drive.mount('/content/drive')
!unzip -q "/content/drive/MyDrive/data_bersih.zip" -d .
```
Siapkan library (model dibuat dengan Keras versi lama):
```
!pip install -q tf_keras
%env TF_USE_LEGACY_KERAS=1
```
Cek model (akurasi seharusnya sekitar 96,7%):
```
!python src/evaluate.py
```
Ekstrak fitur untuk K-Means:
```
!python src/extract_features.py
```
Simpan hasil ke Drive, karena file di Colab hilang saat sesi berakhir:
```
!cp -r outputs /content/drive/MyDrive/cabe_outputs
```

Catatan:
- Jangan jalankan `pip install -r requirements.txt` di Colab.
- `train.py` tidak perlu dijalankan, model sudah ada di `models/`.
- Langkah Colab ini belum diuji. Jika muncul error, kirim pesan errornya ke grup.
=======
>>>>>>> 149f14b84c6c1798d8e4f9fc8fea3d11a42a557e
