"""
Aplikasi Web Simpel Deteksi Penyakit Daun Jagung (FastAPI + PyTorch CNN).

Cara menjalankan:
    uvicorn web_app:app --reload --port 8000
Lalu buka browser ke: http://127.0.0.1:8000
"""

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from predict import CornLeafPredictor

BASE_DIR = Path(__file__).resolve().parent
ONNX_PATH = BASE_DIR / "models" / "corn_leaf_cnn.onnx"
PTH_PATH = BASE_DIR / "models" / "corn_leaf_cnn.pth"
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
MAX_UPLOAD_MB = 15

app = FastAPI(
    title="Deteksi Penyakit Daun Jagung (CNN)",
    description="Web simpel klasifikasi 5 kelas penyakit daun jagung menggunakan CNN PyTorch.",
    version="1.0.0",
)

predictor: Optional[CornLeafPredictor] = None


def get_active_model_path() -> Optional[Path]:
    if ONNX_PATH.exists():
        return ONNX_PATH
    if PTH_PATH.exists():
        return PTH_PATH
    return None


def get_predictor() -> CornLeafPredictor:
    global predictor
    if predictor is None:
        model_path = get_active_model_path()
        if model_path is None:
            raise FileNotFoundError("Model tidak ditemukan (.onnx maupun .pth).")
        predictor = CornLeafPredictor(model_path)
    return predictor


@app.get("/", response_class=HTMLResponse)
async def home():
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=500, detail="File templates/index.html tidak ditemukan.")
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    model_path = get_active_model_path()
    model_ready = model_path is not None
    info = {"status": "ok", "model_ready": model_ready, "model_path": str(model_path) if model_path else None}
    if model_ready:
        try:
            p = get_predictor()
            info["arch"] = p.arch
            info["backend"] = p.backend
            info["classes"] = p.class_names
            info["best_val_acc"] = p.best_val_acc
        except Exception as exc:
            info["model_ready"] = False
            info["error"] = str(exc)
    return JSONResponse(info)


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...)):
    if get_active_model_path() is None:
        raise HTTPException(
            status_code=503,
            detail="Model belum dilatih. Jalankan 'python train.py' terlebih dahulu.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Unggah gambar JPG, PNG, atau WEBP.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"Ukuran file maksimal {MAX_UPLOAD_MB} MB."
        )

    try:
        result = get_predictor().predict_bytes(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal memproses gambar: {exc}") from exc

    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
