"""784 → 128 → 64 → 10 MLP: ReLU, Softmax, sparse CE, Adam."""
import numpy as np

SEED = 42
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
LAYERS = [
    {"name": "Giriş / Flatten", "input": 784, "output": 784, "activation": "—", "params": 0},
    {"name": "Dense 1", "input": 784, "output": 128, "activation": "ReLU", "params": 784 * 128 + 128},
    {"name": "Dense 2", "input": 128, "output": 64, "activation": "ReLU", "params": 128 * 64 + 64},
    {"name": "Çıkış / Dense 3", "input": 64, "output": 10, "activation": "Softmax", "params": 64 * 10 + 10},
]
PARAM_COUNT = sum(layer["params"] for layer in LAYERS)

def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)

def sparse_cross_entropy(logits, labels):
    # LogSumExp ile kararlı softmax cross-entropy; integer sınıf etiketleri.
    shifted = logits - logits.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]))

class DigitMLP:
    def __init__(self, seed=SEED):
        rng = np.random.default_rng(seed)
        self.params = {}
        for i, (fan_in, fan_out) in enumerate([(784,128), (128,64), (64,10)], start=1):
            self.params[f"W{i}"] = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2 / fan_in)).astype(np.float32)
            self.params[f"b{i}"] = np.zeros(fan_out, dtype=np.float32)

    def forward(self, x):
        p = self.params
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0)  # ReLU
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0)  # ReLU
        logits = a2 @ p["W3"] + p["b3"]
        return a1, a2, logits, softmax(logits)

    def predict_proba(self, x):
        return self.forward(x)[-1]  # 10 Softmax olasılığı

    def train_batch(self, x, y, optimizer):
        a1, a2, logits, probs = self.forward(x)
        loss = sparse_cross_entropy(logits, y)
        correct = int(np.sum(probs.argmax(axis=1) == y))
        d3 = probs.copy()
        d3[np.arange(len(y)), y] -= 1
        d3 /= len(y)
        g = {"W3": a2.T @ d3, "b3": d3.sum(axis=0)}
        d2 = (d3 @ self.params["W3"].T) * (a2 > 0)
        g.update(W2=a1.T @ d2, b2=d2.sum(axis=0))
        d1 = (d2 @ self.params["W2"].T) * (a1 > 0)
        g.update(W1=x.T @ d1, b1=d1.sum(axis=0))
        optimizer.step(self.params, g)
        return loss, correct

    def summary(self):
        print("MODEL MİMARİSİ", flush=True)
        for layer in LAYERS:
            print(f'{layer["name"]:<20} | {layer["input"]:>3} → {layer["output"]:>3} | {layer["activation"]:<7} | {layer["params"]:,} parametre', flush=True)
        print(f"Toplam eğitilebilir parametre: {PARAM_COUNT:,}", flush=True)
        assert sum(p.size for p in self.params.values()) == PARAM_COUNT

    def save(self, path):
        np.savez_compressed(path, **self.params)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(model.params):
                raise ValueError("Model ağırlık anahtarları uyuşmuyor.")
            for key, value in model.params.items():
                arr = archive[key]
                if arr.shape != value.shape or not np.isfinite(arr).all():
                    raise ValueError(f"Geçersiz model ağırlığı: {key}")
                model.params[key] = arr.astype(np.float32)
        return model

class Adam:
    def __init__(self, params, lr=LEARNING_RATE, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.lr, self.beta1, self.beta2, self.eps, self.t = lr, beta1, beta2, eps, 0

    def step(self, params, grads):
        self.t += 1
        for key, value in params.items():
            grad = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad * grad
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def train(model, x, y, on_epoch=None, on_progress=None):
    rng = np.random.default_rng(SEED)
    optimizer = Adam(model.params)
    history = []
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(y))
        loss_sum = correct = 0
        for start in range(0, len(y), BATCH_SIZE):
            ix = order[start:start + BATCH_SIZE]
            loss, hits = model.train_batch(x[ix], y[ix], optimizer)
            loss_sum += loss * len(ix)
            correct += hits
            if on_progress and (start // BATCH_SIZE % 30 == 0):
                on_progress(epoch, min(start + len(ix), len(y)), len(y))
        row = {"epoch": epoch, "accuracy": correct / len(y), "loss": loss_sum / len(y)}
        history.append(row)
        print(f"Epoch {epoch}/{EPOCHS} | accuracy={row['accuracy']:.4f} | loss={row['loss']:.4f}", flush=True)
        if on_epoch:
            on_epoch(row)
    return history

def evaluate(model, x, y):
    loss_sum = correct = 0
    confusion = np.zeros((10, 10), dtype=np.int64)
    for start in range(0, len(y), 512):
        bx, by = x[start:start + 512], y[start:start + 512]
        _, _, logits, probs = model.forward(bx)
        pred = probs.argmax(axis=1)
        correct += int((pred == by).sum())
        loss_sum += sparse_cross_entropy(logits, by) * len(by)
        np.add.at(confusion, (by, pred), 1)
    result = {"accuracy": correct / len(y), "loss": loss_sum / len(y), "correct": correct,
              "total": len(y), "confusion": confusion.tolist()}
    print(f"Test accuracy={result['accuracy']:.4f} | Test loss={result['loss']:.4f}", flush=True)
    return result
