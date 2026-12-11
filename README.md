# Klasifikasi Penyakit Daun Jagung (CNN + Web Simpel)

Proyek Machine Learning berbasis **Python + PyTorch CNN** untuk mengklasifikasikan 5 kelas citra daun jagung, dilengkapi **aplikasi web simpel (FastAPI)** yang siap dijalankan di browser.

## 5 Kelas Dataset
- `Common Rust` (Karat Daun Jagung)
- `Corn Leaf Blight` (Hawar Daun Jagung)
- `Gray Leaf Spot` (Bercak Daun Kelabu)
- `Healthy` (Daun Sehat)
- `Insects damage` (Kerusakan Akibat Serangga)

## Struktur Folder
```text
corn_leaf_cnn/
├── model.py           # Arsitektur CNN (MobileNetV2 Transfer Learning & Custom CNN)
├── train.py           # Script training, validasi, evaluasi, & penyimpanan grafik
├── predict.py         # Modul inferensi (bisa dipakai di web atau terminal)
├── web_app.py         # Server web FastAPI + API /api/predict
├── templates/
│   └── index.html     # Tampilan web simpel upload & hasil prediksi
├── models/            # Menyimpan model terlatih (corn_leaf_cnn.pth)
├── outputs/           # Menyimpan grafik akurasi/loss, confusion matrix, & laporan
└── requirements.txt
```

## Cara Menjalankan

Masuk ke folder proyek terlebih dahulu:
```powershell
cd "d:\Lailatul Maghfiroh\Dataset_Daun_Jagung\01_Corn_Leaf_Disease_5Kelas\corn_leaf_cnn"
```

### 1. Training Model CNN

**A. Mode Cepat (uji coba / laptop CPU, 200 gambar per kelas, 5 epoch):**
```powershell
python train.py --arch mobilenet_v2 --max-per-class 200 --epochs 5 --batch-size 32
```

**B. Mode Penuh (seluruh 12.395 gambar — disarankan untuk hasil terbaik):**
```powershell
python train.py --arch mobilenet_v2 --epochs 12 --batch-size 32
```

**C. Jika ingin pakai CNN buatan sendiri dari awal (tanpa transfer learning):**
```powershell
python train.py --arch custom_cnn --epochs 20 --batch-size 32
```

Hasil training otomatis tersimpan di:
- `models/corn_leaf_cnn.pth` (file model untuk web)
- `outputs/training_history.png` (grafik akurasi & loss)
- `outputs/confusion_matrix.png` (confusion matrix data uji)
- `outputs/classification_report.txt` (precision, recall, F1-score)

### 2. Uji Prediksi lewat Terminal (Opsional)
```powershell
python predict.py "..\Healthy\nama_file_gambar.jpg"
```

### 3. Jalankan Web Simpel
```powershell
uvicorn web_app:app --reload --port 8000
```
Lalu buka browser dan akses: **http://127.0.0.1:8000**
