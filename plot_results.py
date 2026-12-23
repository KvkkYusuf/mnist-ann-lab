"""Kayıtlı rapordan PNG grafikleri ve örnek görüntüleri üretir.
Opsiyonel kurulum: pip install matplotlib
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / "artifacts" / "report.json").read_text(encoding="utf-8"))
target = ROOT / "artifacts" / "exports"
target.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"figure.dpi":140})
h=report["history"]
epochs=[item["epoch"] for item in h]
fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
for ax,key,title,color in zip(axs,["accuracy","loss"],["Eğitim doğruluğu (%)","Eğitim kaybı"],["#14896f","#3568ba"]):
    values=[item[key]*(100 if key=="accuracy" else 1) for item in h]
    ax.plot(epochs,values,marker="o",linewidth=2.5,color=color)
    ax.set(title=title,xlabel="Epoch",xticks=epochs)
    ax.grid(alpha=.2)
    for epoch,value in zip(epochs,values):
        ax.annotate(f"{value:.2f}" if key=="accuracy" else f"{value:.4f}",(epoch,value),
                    textcoords="offset points",xytext=(0,9),ha="center",fontsize=9)
    ax.margins(y=.16)
fig.suptitle("MNIST MLP | 5 epoch eğitim sonuçları",fontweight="bold")
fig.savefig(target/"egitim_grafikleri.png",bbox_inches="tight")
plt.close(fig)

def gallery(items,title,name,pred=False):
    fig,axs=plt.subplots(1,5,figsize=(10,2.9),layout="constrained")
    fig.suptitle(title,fontweight="bold")
    for ax,item in zip(axs,items):
        ax.imshow(np.array(item["pixels"]).reshape(28,28),cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        if pred:
            ax.set_title(f"Gerçek: {item['label']} | Tahmin: {item['prediction']}\nGüven: %{item['confidence']*100:.1f}",
                         fontsize=10,color="#14896f" if item["label"]==item["prediction"] else "#c73d50")
        else:
            ax.set_title(f"Etiket: {item['label']}")
        ax.axis("off")
    fig.savefig(target/name,bbox_inches="tight")
    plt.close(fig)

gallery(report["dataset_samples"],"MNIST eğitim veri setinden 5 görüntü","egitim_ornekleri.png")
gallery(report["predictions"],"MNIST test veri setinden 5 tahmin","test_tahminleri.png",True)
print("PNG çıktıları:",target)

# CSV exports (matches current saved experiment).
import csv
with (ROOT / "artifacts" / "epoch_results.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["epoch", "accuracy", "loss"])
    writer.writeheader()
    writer.writerows(report["history"])
test = report["test"]
with (ROOT / "artifacts" / "test_results.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["accuracy", "loss", "correct", "incorrect", "total"])
    writer.writeheader()
    writer.writerow({k: test[k] for k in ("accuracy", "loss", "correct", "total")} | {"incorrect": test["total"] - test["correct"]})
with (ROOT / "artifacts" / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["index", "label", "prediction", "confidence", "correct"])
    writer.writeheader()
    writer.writerows([{k: item[k] for k in ("index", "label", "prediction", "confidence")} | {"correct": item["label"] == item["prediction"]} for item in report["predictions"]])
