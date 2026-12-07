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
