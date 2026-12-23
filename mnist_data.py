"""MNIST IDX yükleme, doğrulama, normalizasyon."""
from pathlib import Path
import gzip
import struct
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FILES = (
    "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz",
)
MIRRORS = ("https://storage.googleapis.com/cvdf-datasets/mnist/",
           "https://ossci-datasets.s3.amazonaws.com/mnist/")

def ensure_files():
    DATA.mkdir(exist_ok=True)
    for filename in FILES:
        dest = DATA / filename
        if dest.is_file():
            continue
        errors = []
        for url in MIRRORS:
            tmp = dest.with_suffix(".tmp")
            try:
                with urllib.request.urlopen(url + filename, timeout=60) as response:
                    with tmp.open("wb") as out:
                        out.write(response.read())
                tmp.replace(dest)
                break
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                errors.append(str(exc))
        else:
            raise RuntimeError(f"{filename} indirilemedi: {'; '.join(errors)}")

def read_images(path, expected):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        body = f.read()
    if (magic, count, rows, cols) != (2051, expected, 28, 28) or len(body) != expected * 784:
        raise ValueError(f"Geçersiz MNIST görüntü dosyası: {path.name}")
    return np.frombuffer(body, dtype=np.uint8).reshape(count, 28, 28)

def read_labels(path, expected):
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        body = f.read()
    if (magic, count) != (2049, expected) or len(body) != expected:
        raise ValueError(f"Geçersiz MNIST etiket dosyası: {path.name}")
    labels = np.frombuffer(body, dtype=np.uint8)
    if np.any(labels > 9):
        raise ValueError("MNIST etiketleri 0–9 aralığında olmalıdır.")
    return labels.astype(np.int64)

def normalize(images):
    return np.asarray(images, dtype=np.float32).reshape(-1, 784) / np.float32(255.0)

def load_mnist():
    ensure_files()
    train_images = read_images(DATA / FILES[0], 60000)
    train_labels = read_labels(DATA / FILES[1], 60000)
    test_images = read_images(DATA / FILES[2], 10000)
    test_labels = read_labels(DATA / FILES[3], 10000)
    print(f"Eğitim görüntüleri: {train_images.shape} | Etiketler: {train_labels.shape}", flush=True)
    print(f"Test görüntüleri: {test_images.shape} | Etiketler: {test_labels.shape}", flush=True)
    train, test = normalize(train_images), normalize(test_images)
    print(f"Normalize edilmiş eğitim: {train.shape}, test: {test.shape}; piksel aralığı [0,1]", flush=True)
    return train, train_labels, test, test_labels

def examples(x, y, indexes):
    return [{"index": int(i), "label": int(y[i]),
             "pixels": np.rint(x[i] * 255).astype(np.uint8).tolist()} for i in indexes]
