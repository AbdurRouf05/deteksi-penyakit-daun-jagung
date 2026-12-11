"""
Modul Inferensi (Prediksi) Model CNN Penyakit Daun Jagung.

Mendukung dua backend:
1. ONNX Runtime (.onnx) — ringan & cepat untuk server web/Vercel (tanpa PyTorch).
2. PyTorch (.pth) — fallback jika file .onnx tidak tersedia.

Bisa diimpor oleh aplikasi web (FastAPI) maupun dijalankan via terminal:
    python predict.py "path/ke/gambar_daun.jpg"
"""

import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DISEASE_INFO: Dict[str, Dict[str, str]] = {
    "Common Rust": {
        "nama_id": "Karat Daun Jagung (Common Rust)",
        "status": "Terdeteksi Penyakit",
        "severity": "warning",
        "deskripsi": (
            "Disebabkan oleh jamur Puccinia sorghi. Ditandai dengan bintik-bintik "
            "pustula berwarna cokelat kemerahan hingga oranye di permukaan daun."
        ),
        "penanganan": (
            "Gunakan varietas jagung tahan karat, jaga sanitasi lahan, atur jarak tanam "
            "agar sirkulasi udara baik, dan pertimbangkan fungisida berbahan aktif "
            "azoksistrobin atau mankozeb jika serangan meluas."
        ),
    },
    "Corn Leaf Blight": {
        "nama_id": "Hawar Daun Jagung (Corn Leaf Blight)",
        "status": "Terdeteksi Penyakit",
        "severity": "danger",
        "deskripsi": (
            "Umumnya disebabkan oleh jamur Exserohilum turcicum. Gejala berupa bercak "
            "memanjang berbentuk cerutu berwarna abu-abu kehijauan hingga cokelat kering."
        ),
        "penanganan": (
            "Lakukan rotasi tanaman dengan non-serealia, bersihkan sisa tanaman terinfeksi "
            "setelah panen, hindari kelembapan berlebih, dan aplikasikan fungisida sesuai anjuran."
        ),
    },
    "Gray Leaf Spot": {
        "nama_id": "Bercak Daun Kelabu (Gray Leaf Spot)",
        "status": "Terdeteksi Penyakit",
        "severity": "danger",
        "deskripsi": (
            "Disebabkan oleh jamur Cercospora zeae-maydis. Bercak berbentuk persegi panjang "
            "sempit berwarna abu-abu kecokelatan yang dibatasi oleh tulang daun."
        ),
        "penanganan": (
            "Terapkan rotasi tanaman minimal 1-2 musim, pilih benih varietas toleran, "
            "kelola residu tanaman dengan pengolahan tanah yang baik, serta gunakan fungisida "
            "bila intensitas serangan melewati ambang ekonomi."
        ),
    },
    "Healthy": {
        "nama_id": "Daun Jagung Sehat (Healthy)",
        "status": "Kondisi Sehat",
        "severity": "healthy",
        "deskripsi": (
            "Daun tampak hijau segar, tidak ditemukan gejala bercak jamur, karat, "
            "hawar, maupun kerusakan fisik akibat gigitan serangga."
        ),
        "penanganan": (
            "Pertahankan pemupukan berimbang, pengairan yang cukup, serta lakukan "
            "pemantauan rutin minimal seminggu sekali untuk deteksi dini."
        ),
    },
    "Insects damage": {
        "nama_id": "Kerusakan Akibat Hama Serangga (Insects Damage)",
        "status": "Terdeteksi Serangan Hama",
        "severity": "warning",
        "deskripsi": (
            "Terlihat bekas gigitan, lubang tidak beraturan, atau robekan pada helai daun "
            "yang umumnya disebabkan oleh ulat grayak (Spodoptera frugiperda), belalang, "
            "atau kumbang pemakan daun."
        ),
        "penanganan": (
            "Periksa bagian pucuk dan bawah daun untuk menemukan larva/hama, gunakan "
            "pengendalian hayati (musuh alami/feromon), atau aplikasikan insektisida "
            "nabati/kimia secara bijak sesuai dosis anjuran."
        ),
    },
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _preprocess_pil(image: Image.Image, img_size: int) -> np.ndarray:
    img = ImageOps.exif_transpose(image).convert("RGB")
    img = img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)


class CornLeafPredictor:
    """Wrapper model CNN terlatih untuk prediksi citra daun jagung."""

    def __init__(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"File model tidak ditemukan di '{self.model_path}'. "
                "Jalankan train.py terlebih dahulu untuk melatih model."
            )

        self.backend = "onnx" if self.model_path.suffix.lower() == ".onnx" else "pytorch"
        self.img_size = 224
        self.arch = "mobilenet_v2"
        self.best_val_acc: Optional[float] = None
        self.class_names: List[str] = []

        if self.backend == "onnx":
            self._init_onnx()
        else:
            self._init_pytorch()

    def _init_onnx(self) -> None:
        import onnxruntime as ort

        meta_path = self.model_path.parent / "model_meta.json"
        class_path = self.model_path.parent / "class_names.json"

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.arch = meta.get("arch", "mobilenet_v2")
            self.img_size = int(meta.get("img_size", 224))
            self.best_val_acc = meta.get("best_val_acc", None)
            self.class_names = list(meta.get("class_names", []))
        elif class_path.exists():
            self.class_names = list(json.loads(class_path.read_text(encoding="utf-8")))

        if not self.class_names:
            self.class_names = list(DISEASE_INFO.keys())

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _init_pytorch(self) -> None:
        import torch
        from model import build_model

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)

        self.arch = checkpoint["arch"]
        self.img_size = int(checkpoint.get("img_size", 224))
        self.class_names = list(checkpoint["class_names"])
        self.best_val_acc = checkpoint.get("best_val_acc", None)

        self.model = build_model(
            arch=self.arch,
            num_classes=len(self.class_names),
            pretrained=False,
            freeze_backbone=False,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict_pil(self, image: Image.Image) -> dict:
        arr = _preprocess_pil(image, self.img_size)

        if self.backend == "onnx":
            logits = self.session.run(None, {self.input_name: arr})[0][0]
            probs = _softmax(logits).tolist()
        else:
            with self.torch.no_grad():
                tensor = self.torch.from_numpy(arr).to(self.device)
                logits = self.model(tensor)
                probs = self.torch.softmax(logits, dim=1)[0].cpu().tolist()

        ranked = sorted(
            [
                {"label": name, "confidence": round(float(prob) * 100.0, 2)}
                for name, prob in zip(self.class_names, probs)
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        top = ranked[0]
        info = DISEASE_INFO.get(
            top["label"],
            {
                "nama_id": top["label"],
                "status": "Terdeteksi",
                "severity": "warning",
                "deskripsi": "Informasi kelas belum tersedia.",
                "penanganan": "Konsultasikan dengan penyuluh pertanian setempat.",
            },
        )

        return {
            "predicted_class": top["label"],
            "confidence": top["confidence"],
            "nama_id": info["nama_id"],
            "status": info["status"],
            "severity": info["severity"],
            "deskripsi": info["deskripsi"],
            "penanganan": info["penanganan"],
            "probabilities": ranked,
            "model_arch": self.arch,
        }

    def predict_bytes(self, data: bytes) -> dict:
        with Image.open(io.BytesIO(data)) as img:
            return self.predict_pil(img)

    def predict_file(self, image_path: Union[str, Path]) -> dict:
        with Image.open(image_path) as img:
            return self.predict_pil(img)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Penggunaan: python predict.py <path_gambar_daun>")
        sys.exit(1)

    base = Path(__file__).resolve().parent / "models"
    onnx_model = base / "corn_leaf_cnn.onnx"
    pth_model = base / "corn_leaf_cnn.pth"
    chosen = onnx_model if onnx_model.exists() else pth_model

    predictor = CornLeafPredictor(chosen)
    result = predictor.predict_file(sys.argv[1])

    print("\n=== HASIL PREDIKSI DAUN JAGUNG ===")
    print(f"Prediksi   : {result['nama_id']} ({result['confidence']}%)")
    print(f"Status     : {result['status']}")
    print(f"Deskripsi  : {result['deskripsi']}")
    print(f"Penanganan : {result['penanganan']}")
    print("\nProbabilitas Semua Kelas:")
    for item in result["probabilities"]:
        print(f"  - {item['label']:20s}: {item['confidence']:6.2f}%")
