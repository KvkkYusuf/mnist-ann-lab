"""Terminalden deney çalıştırır ve arayüz için gerçek çıktıları kaydeder."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import json
from pathlib import Path
import numpy as np
from mnist_data import load_mnist, examples
from model import DigitMLP, train, evaluate, SEED

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

def test_samples(model, x, y, indexes):
    result = examples(x, y, indexes)
    probabilities = model.predict_proba(x[indexes])
    for item, probs in zip(result, probabilities):
        item["prediction"] = int(probs.argmax())
        item["confidence"] = float(probs.max())
        item["probabilities"] = probs.tolist()
    return result

def save_run(model, report):
    ARTIFACTS.mkdir(exist_ok=True)
    model.save(ARTIFACTS / "model.tmp.npz")
    (ARTIFACTS / "model.tmp.npz").replace(ARTIFACTS / "model.npz")
    tmp = ARTIFACTS / "report.tmp.json"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(ARTIFACTS / "report.json")

def run():
    x, y, xt, yt = load_mnist()
    model = DigitMLP()
    model.summary()
    history = train(model, x, y)
    report = {"seed": SEED, "history": history, "test": evaluate(model, xt, yt),
              "dataset_samples": examples(x, y, np.random.default_rng(SEED).choice(len(y), 5, replace=False)),
              "predictions": test_samples(model, xt, yt, np.random.default_rng(SEED + 1).choice(len(yt), 5, replace=False))}
    save_run(model, report)
    return report

if __name__ == "__main__":
    run()
