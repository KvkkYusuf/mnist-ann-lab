"""Yerel FastAPI uygulaması. Çalıştır: python app.py"""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")
import json
import threading
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from mnist_data import load_mnist, examples
from model import DigitMLP, train, evaluate, LAYERS, PARAM_COUNT, EPOCHS, BATCH_SIZE, LEARNING_RATE, SEED
from train import test_samples, save_run

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
app = FastAPI(title="MNIST ANN Lab", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
lock = threading.RLock()
dataset = None
model = None
report = {}
phase = "idle"
progress = 0.0
message = "MNIST verisini yükleyerek başlayın."
error = ""
live_history = []

try:
    if (ARTIFACTS / "model.npz").exists() and (ARTIFACTS / "report.json").exists():
        model = DigitMLP.load(ARTIFACTS / "model.npz")
        report = json.loads((ARTIFACTS / "report.json").read_text(encoding="utf-8"))
        message = "Önceden eğitilmiş model hazır. Yeniden eğitim için MNIST'i yükleyin."
        model.summary()
except Exception as exc:
    model, report = None, {}
    message = f"Kayıtlı model yüklenemedi: {exc}"

def state():
    with lock:
        training = phase == "training"
        return {
            "phase": phase, "progress": progress, "message": message, "error": error,
            "dataset_loaded": dataset is not None, "model_ready": model is not None,
            "dataset": {"train_images": [60000, 28, 28], "train_labels": [60000],
                        "test_images": [10000, 28, 28], "test_labels": [10000],
                        "normalized_train": [60000, 784], "normalized_test": [10000, 784],
                        "pixel_range": [0, 1]},
            "layers": LAYERS, "params": PARAM_COUNT,
            "config": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                       "optimizer": "Adam", "loss": "Sparse categorical cross-entropy",
                       "metric": "Accuracy", "seed": SEED},
            "history": list(live_history if training else report.get("history", [])),
            "test": None if training else report.get("test"),
            "dataset_samples": report.get("dataset_samples", []),
            "predictions": [] if training else report.get("predictions", []),
        }

def set_status(fraction, text):
    global progress, message
    with lock:
        progress, message = fraction, text

def launch(job, initial_phase, initial_message):
    global phase, progress, message, error
    with lock:
        if phase != "idle":
            raise HTTPException(409, "Başka bir işlem devam ediyor.")
        phase, progress, message, error = initial_phase, 0.0, initial_message, ""
    def wrapper():
        global phase, progress, message, error
        try:
            job()
            with lock:
                progress = 1.0
        except Exception as exc:
            with lock:
                error = str(exc)
                message = "İşlem tamamlanamadı. Tekrar deneyin."
            print(f"HATA: {exc}", flush=True)
        finally:
            with lock:
                phase = "idle"
    threading.Thread(target=wrapper, daemon=True).start()
    return state()

@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/state")
def get_state():
    return state()

@app.post("/api/dataset/load")
def load_data():
    def job():
        global dataset
        data = load_mnist()
        samples = examples(data[0], data[1], np.random.default_rng(SEED).choice(len(data[1]), 5, replace=False))
        with lock:
            dataset = data
            report["dataset_samples"] = samples
        set_status(1.0, "MNIST yüklendi ve görüntüler normalize edildi.")
    return launch(job, "loading", "MNIST veri seti yükleniyor…")

@app.post("/api/train")
def train_model():
    with lock:
        if dataset is None:
            raise HTTPException(400, "Önce MNIST'i yükleyin.")
        if phase != "idle":
            raise HTTPException(409, "Başka bir işlem devam ediyor.")
        live_history.clear()
        x, y, xt, yt = dataset
    def job():
        global model, report
        new_model = DigitMLP()
        new_model.summary()
        def on_epoch(row):
            with lock:
                live_history.append(row)
            set_status(row["epoch"] / EPOCHS * 0.94, f"Epoch {row['epoch']}/{EPOCHS} tamamlandı.")
        def on_progress(epoch, seen, total):
            set_status(((epoch - 1) + seen / total) / EPOCHS * 0.94,
                       f"Epoch {epoch}/{EPOCHS} • {seen:,}/{total:,} görüntü")
        history = train(new_model, x, y, on_epoch, on_progress)
        set_status(0.95, "10.000 test görüntüsü değerlendiriliyor…")
        results = evaluate(new_model, xt, yt)
        with lock:
            samples = report.get("dataset_samples", [])
        new_report = {"seed": SEED, "history": history, "test": results,
                      "dataset_samples": samples,
                      "predictions": test_samples(new_model, xt, yt, np.random.default_rng(SEED + 1).choice(len(yt), 5, replace=False))}
        save_run(new_model, new_report)
        with lock:
            model, report = new_model, new_report
        set_status(1.0, "Eğitim ve test tamamlandı. Model kaydedildi.")
    return launch(job, "training", "Eğitim başlatılıyor…")

@app.post("/api/test")
def test_model():
    with lock:
        if dataset is None or model is None:
            raise HTTPException(400, "Test için veri setini yükleyin ve modeli eğitin.")
        chosen_model, x, y = model, dataset[2], dataset[3]
    def job():
        test = evaluate(chosen_model, x, y)
        predictions = test_samples(chosen_model, x, y, np.random.default_rng().choice(len(y), 5, replace=False))
        with lock:
            new_report = {**report, "test": test, "predictions": predictions}
        save_run(chosen_model, new_report)
        with lock:
            report.update(new_report)
        set_status(1.0, "Test tamamlandı. Beş yeni örnek seçildi.")
    return launch(job, "testing", "Model test ediliyor…")

@app.post("/api/samples/{kind}")
def refresh_samples(kind: Literal["train", "test"]):
    with lock:
        if phase != "idle" or dataset is None:
            raise HTTPException(409, "Önce veriyi yükleyin ve işlemin bitmesini bekleyin.")
        if kind == "train":
            x, y = dataset[:2]
            report["dataset_samples"] = examples(x, y, np.random.default_rng().choice(len(y), 5, replace=False))
        else:
            if model is None:
                raise HTTPException(400, "Model henüz eğitilmedi.")
            x, y = dataset[2:]
            report["predictions"] = test_samples(model, x, y, np.random.default_rng().choice(len(y), 5, replace=False))
    return state()

class DrawRequest(BaseModel):
    pixels: list[float]

@app.post("/api/predict")
def predict(payload: DrawRequest):
    if len(payload.pixels) != 784:
        raise HTTPException(400, "Tam olarak 784 piksel gereklidir.")
    x = np.asarray(payload.pixels, dtype=np.float32)
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1) or x.max() == 0:
        raise HTTPException(400, "Bir rakam çizin. Piksel değerleri 0–1 olmalıdır.")
    with lock:
        if model is None or phase != "idle":
            raise HTTPException(409, "Model henüz hazır değil.")
        probs = model.predict_proba(x.reshape(1, 784))[0]
    return {"prediction": int(probs.argmax()), "confidence": float(probs.max()), "probabilities": probs.tolist()}

@app.get("/api/report")
def download_report():
    path = ARTIFACTS / "report.json"
    if not path.exists():
        raise HTTPException(404, "Henüz kayıtlı deney raporu yok.")
    return FileResponse(path, filename="mnist_deney_raporu.json", media_type="application/json")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
