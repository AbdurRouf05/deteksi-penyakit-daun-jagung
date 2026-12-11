# Panduan Setup & Menjalankan Aplikasi Deteksi Penyakit Daun Jagung (CNN)

Panduan ini berisi langkah-langkah lengkap untuk memasang (*setup*), menjalankan aplikasi web di laptop, melatih ulang model di Google Colab, serta opsi deploy online secara gratis.

---

## 1. Prasyarat Sistem

Pastikan di komputer sudah terpasang:
- **Python 3.10+** (disarankan Python 3.10 atau 3.11)
- **pip** (biasanya sudah ikut terpasang bersama Python)
- **Git** (jika ingin *clone* dari GitHub)

Cek versi Python di terminal / PowerShell:
```powershell
python --version
pip --version
```

---

## 2. Struktur Proyek

```text
corn_leaf_cnn/
├── model.py                     # Arsitektur CNN (MobileNetV2 & CustomCornCNN)
├── train.py                     # Script training & evaluasi model (lokal)
├── train_colab.ipynb            # Notebook training cepat menggunakan GPU T4 Google Colab
├── predict.py                   # Modul inferensi (loading model .pth & prediksi gambar)
├── web_app.py                   # Server web FastAPI + endpoint /api/predict
├── templates/
│   └── index.html               # Antarmuka web (upload foto & hasil klasifikasi)
├── models/
│   ├── corn_leaf_cnn.pth        # File model PyTorch terlatih (MobileNetV2, 5 kelas)
│   └── class_names.json         # Daftar nama kelas
├── outputs/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── training_history.png
│   └── metrics.json
├── CATATAN_LENGKAP_PROYEK.pdf   # Penjelasan lengkap dari nol untuk dipelajari & dipresentasikan
├── PANDUAN_SETUP.md             # Panduan setup & menjalankan proyek ini
├── README.md                    # Ringkasan proyek
└── requirements.txt             # Daftar library Python yang dibutuhkan
```

---

## 3. Instalasi (Setup Awal)

### Langkah 1 — Masuk ke Folder Proyek
Jika mengunduh dari GitHub:
```powershell
git clone <URL_REPO_GITHUB_ANDA>
cd corn_leaf_cnn
```
Atau jika sudah ada di laptop:
```powershell
cd "d:\Lailatul Maghfiroh\ml tugas akhir\corn_leaf_cnn"
```

### Langkah 2 — (Opsional tapi Disarankan) Buat Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Langkah 3 — Install Library yang Dibutuhkan
```powershell
pip install -r requirements.txt
```

Library utama yang terpasang: `torch`, `torchvision`, `pillow`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`, `fastapi`, `uvicorn`, `python-multipart`.

---

## 4. Menjalankan Aplikasi Web (Lokal)

Pastikan file model `models/corn_leaf_cnn.pth` sudah tersedia, lalu jalankan:
```powershell
python -m uvicorn web_app:app --reload --port 8000
```

Jika berhasil, terminal akan menampilkan:
```text
Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Buka browser dan akses:
- **Halaman Web:** `http://127.0.0.1:8000`
- **Cek Status Model (JSON):** `http://127.0.0.1:8000/api/health`

> **Catatan:** Jika perintah `uvicorn` langsung tidak dikenali di PowerShell Windows, selalu gunakan `python -m uvicorn ...`.

---

## 5. Uji Prediksi Lewat Terminal (CLI)

Selain lewat web, Anda juga bisa menguji 1 gambar langsung dari terminal:
```powershell
python predict.py "path\ke\gambar_daun.jpg"
```

---

## 6. Training Ulang Model (Opsional)

Model `models/corn_leaf_cnn.pth` sudah tersedia dan terlatih (akurasi uji **98,92%**). Namun jika ingin melatih ulang:

### Opsi A — Menggunakan Google Colab (GPU T4 Gratis, Disarankan)
1. Siapkan file ZIP berisi 5 folder kelas dataset (`Common Rust`, `Corn Leaf Blight`, `Gray Leaf Spot`, `Healthy`, `Insects damage`) bernama `dataset_jagung.zip`.
2. Unggah `dataset_jagung.zip` ke Google Drive (`MyDrive/dataset_jagung.zip`).
3. Buka [Google Colab](https://colab.research.google.com), unggah `train_colab.ipynb`.
4. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU → Save**.
5. Jalankan **Runtime → Run all**.
6. Di akhir sel, `hasil_training_colab.zip` otomatis terunduh. Ekstrak isinya ke folder `corn_leaf_cnn/`.

### Opsi B — Training di Laptop (CPU)
```powershell
# Mode cepat (200 gambar/kelas, 5 epoch):
python train.py --data-dir "..\Dataset_Daun_Jagung\01_Corn_Leaf_Disease_5Kelas" --arch mobilenet_v2 --max-per-class 200 --epochs 5 --batch-size 32

# Mode penuh:
python train.py --data-dir "..\Dataset_Daun_Jagung\01_Corn_Leaf_Disease_5Kelas" --arch mobilenet_v2 --epochs 12 --batch-size 32
```

---

## 7. Opsi Deploy Online (Hosting Gratis)

| Platform | Cocok untuk Proyek Ini? | Keterangan |
| :--- | :--- | :--- |
| **Hugging Face Spaces** | **Sangat Cocok (Gratis 16 GB RAM)** | Pakai Docker + FastAPI, langsung bisa menjalankan `torch` + `corn_leaf_cnn.pth` tanpa ubah kode. |
| **Render / Koyeb** | **Cocok dengan penyesuaian** | Free tier (512 MB RAM) perlu `torch` versi CPU-only atau konversi model ke **ONNX** (`onnxruntime`) agar muat di RAM. |
| **Vercel / Netlify** | **Tidak cocok langsung untuk PyTorch** | Batas ukuran bundle serverless (~250 MB) jauh lebih kecil dari `torch` + `torchvision`. Bisa dipakai jika model diubah ke **ONNX** (`onnxruntime`) atau Vercel hanya dipakai untuk frontend. |
