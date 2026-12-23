# MNIST Lab — Yapay Sinir Ağları ile El Yazısı Rakam Tanıma

**Öğrenci:** Yusuf Emin Kavak  
**Öğrenci numarası:** 25019921049  
**Üniversite:** Bartın Üniversitesi  
**Bölüm:** Yapay Zekâ Operatörlüğü  
**Çalışma:** Yapay Sinir Ağları Ödevi — Aralık 2026

## Ödev raporu (Word)

[MNIST Yapay Sinir Ağları Ödev Raporu (.docx)](docs/MNIST_Yapay_Sinir_Aglari_Odev_Raporu.docx) — model mimarisi, gerçek eğitim ve test sonuçları, grafikler ve Aşama 5 sorularının cevapları.

## Projenin amacı

MNIST veri setini kullanarak el yazısıyla yazılmış 0–9 arasındaki rakamları sınıflandırabilen, iki gizli katmanlı çok katmanlı algılayıcı (MLP) modelini geliştirdim. Modeli NumPy ile sıfırdan oluşturdum; ileri yayılım, geri yayılım (backpropagation), ReLU, Softmax, çapraz entropi ve Adam optimizasyonunu doğrudan uyguladım.

FastAPI tabanlı Türkçe web arayüzünde veri seti örnekleri, normalizasyon, model mimarisi, eğitim grafikleri, test metrikleri ve tahminler gösterilir. Kullanıcı, çizim alanında kendi rakamını yazarak 10 sınıfa ait tahmin olasılıklarını inceleyebilir.

## Kullanılan veri seti

[MNIST Handwritten Digit Database](http://yann.lecun.com/exdb/mnist/) 

- 60.000 eğitim görüntüsü ve 10.000 test görüntüsü.
- Her görüntü 28 × 28 piksel, gri tonlamalıdır.
- Etiketler 0–9 arasındaki 10 sınıftır.
- Normalizasyon: piksel değerlerini 255'e bölerek 0–1 aralığına dönüştürdüm. Görüntüleri 784 elemanlı vektörlere düzleştirdim.
- Test veri seti model eğitimi sırasında kullanılmaz.

| Veri | Görüntü boyutu | Etiket boyutu | Flatten sonrası |
|---|---|---|---|
| Eğitim | `(60000, 28, 28)` | `(60000,)` | `(60000, 784)` |
| Test | `(10000, 28, 28)` | `(10000,)` | `(10000, 784)` |

![MNIST eğitim kümesinden beş görüntü ve gerçek etiketleri](artifacts/exports/egitim_ornekleri.png)

## Teknolojiler ve kütüphaneler

| Teknoloji | Kullanım amacı |
|---|---|
| Python 3.10–3.13 | Uygulama dili (3.12 ile test edildi) |
| NumPy | Matris işlemleri, model, optimizasyon, veri ön işleme |
| FastAPI | Yerel REST API, eğitim ve test işlerinin yönetimi |
| Uvicorn | ASGI sunucusu |
| HTML5, CSS3, JavaScript | Responsive web arayüzü, grafikler, çizim alanı |
| Matplotlib (isteğe bağlı) | PNG görsellerini yeniden üretme |
| unittest | Model ve veri seti otomatik testleri |

Model CPU üzerinde çalışır; TensorFlow veya PyTorch gerekmez.

## Model mimarisi

```mermaid
flowchart LR
 A["Giriş: 784"] --> B["Gizli 1: 128 / ReLU"]
 B --> C["Gizli 2: 64 / ReLU"]
 C --> D["Çıkış: 10 / Softmax"]
```

| Katman | Nöron sayısı | Aktivasyon | Eğitilebilir parametre |
|---|---:|---|---:|
| Giriş / Flatten | 784 | — | 0 |
| Gizli katman 1 (Dense) | 128 | ReLU | 784 × 128 + 128 = 100.480 |
| Gizli katman 2 (Dense) | 64 | ReLU | 128 × 64 + 64 = 8.256 |
| Çıkış (Dense) | 10 | Softmax | 64 × 10 + 10 = 650 |
| **Toplam** | | | **109.386** |

## Eğitim parametreleri

| Parametre | Değer |
|---|---|
| Optimizer | Adam |
| Öğrenme oranı (learning rate) | 0.001 |
| Epoch | 5 |
| Batch size | 64 (son batch 32 örnek) |
| Loss function | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Rastgelelik tohumu (seed) | 42 |

## Eğitim ve test sonuçları

Aşağıdaki değerler gerçek MNIST eğitimi sırasında ölçülmüştür; örnek veya tahmini değerler değildir. Modelin eğitim doğruluğu her batch'teki güncelleme öncesi tahminlerin örnek ağırlıklı ortalamasıdır.

| Epoch | Eğitim doğruluğu | Eğitim kaybı |
|---:|---:|---:|
| 1 | %92,00 | 0,2754 |
| 2 | %96,68 | 0,1112 |
| 3 | %97,61 | 0,0778 |
| 4 | %98,21 | 0,0573 |
| 5 | %98,50 | 0,0468 |

![Beş epoch boyunca eğitim doğruluğu ve eğitim kaybı](artifacts/exports/egitim_grafikleri.png)

### Bağımsız test sonucu

| Metrik | Sonuç |
|---|---:|
| **Test doğruluğu** | **%97,88** |
| Test kaybı | 0,0706 |
| Doğru sınıflandırılan örnek | 9.788 |
| Yanlış sınıflandırılan örnek | 212 |
| Test örneği | 10.000 |

### Beş örnek tahmin

![Test kümesinden beş farklı görüntünün gerçek etiketleri ve model tahminleri](artifacts/exports/test_tahminleri.png)

| Test kümesi indeksi | Gerçek etiket | Model tahmini |
|---:|---:|---:|
| 860 | 6 | 6 |
| 6861 | 4 | 4 |
| 6495 | 8 | 8 |
| 8263 | 3 | 3 |
| 5032 | 4 | 4 |

Gösterilen beş örneğin tamamı doğru tahmin edilmiştir; genel başarı oranı tüm 10.000 test görüntüsünden hesaplanmıştır. Görsellerdeki güven oranları yuvarlanmış Softmax olasılıklarıdır, kesinlik garantisi değildir.

**Ölçüm dosyaları:** [Epoch sonuçları (CSV)](artifacts/epoch_results.csv) · [Test sonuçları (CSV)](artifacts/test_results.csv) · [Tahmin sonuçları (CSV)](artifacts/predictions.csv) · [Ayrıntılı deney raporu (JSON)](artifacts/report.json)

## Aşama 5 — Sorular ve cevaplar

### 1. Görüntüleri neden normalize ettiniz?

MNIST görüntülerinin piksel değerleri 0–255 arasında değişmektedir. Her pikseli 255'e bölüp 0–1 aralığına dönüştürdüm. Bu sayede modelin girişleri benzer bir ölçekte işleyebilmesini, ağırlık güncellemelerinin daha kararlı gerçekleşmesini ve eğitimin daha verimli olmasını amaçladım.

### 2. Çıkış katmanında neden 10 nöron kullandınız?

MNIST veri setinde 0'dan 9'a kadar 10 farklı rakam sınıfı bulunmaktadır. Her rakamı bir nöron temsil edecek şekilde 10 çıkış nöronu kullandım. Model, bu nöronların ürettiği değerler üzerinden görüntünün hangi rakama ait olduğunu belirler.

### 3. Softmax aktivasyon fonksiyonunun görevi nedir?

Softmax, çıkış katmanındaki ham skorları 0 ile 1 arasında ve toplamı 1 olan olasılık değerlerine dönüştürür. Böylece her rakam sınıfı için bir olasılık elde ederim ve en yüksek olasılığa sahip rakamı tahmin olarak seçerim.

### 4. 60.000 eğitim örneği, 64 batch size ve 5 epoch için bir epoch içerisindeki ve toplam iterasyon sayısını hesaplayınız. Son eksik batch'in de işlendiğini kabul ediniz.

- 60.000 / 64 = 937,5
- 937 tam batch × 64 = 59.968 görüntü.
- Son eksik batch: 60.000 - 59.968 = 32 görüntü.
- Bir epoch: 937 + 1 = **938 iterasyon**.
- 5 epoch: 938 × 5 = **4.690 iterasyon**.

Her iterasyonda bir batch işlenir ve model parametreleri Adam ile güncellenir.

### 5. Modelinizin başarı oranı nedir? Modelinizin performansını artırmak için neler yapılabilir?

Beş epoch sonunda eğitim doğruluğum %98,50, test doğruluğum **%97,88** ve test kaybım 0,0706 olarak ölçüldü. 10.000 test görüntüsünden 9.788'ini doğru sınıflandırdım. Performansı artırmak için:

- Epoch sayısını, batch size ve learning rate değerlerini doğrulama veri setiyle karşılaştırabilirim.
- Gizli katman ve nöron sayılarının farklı kombinasyonlarını deneyebilirim.
- Görüntüleri daha iyi temsil etmek için CNN mimarisini kullanabilirim.
- Küçük rotasyonlar ve kaydırmalarla veri artırımı (data augmentation) uygulayabilirim.
- Aşırı öğrenme görüldüğünde Dropout veya erken durdurma yöntemini uygulayabilirim.
- Hiperparametre seçimini validasyon setiyle yapıp test kümesini yalnızca nihai değerlendirmede kullanabilirim.

## Kurulum ve çalıştırma

Python 3.10–3.13 önerilir. Repository'yi klonladıktan sonra proje dizininde aşağıdaki komutları çalıştırın.

Windows (PowerShell):

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Alternatif: `KURULUM.bat`, ardından `BASLAT.bat` dosyasını çift tıklayın.

Linux veya macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Tarayıcıda [http://127.0.0.1:8000](http://127.0.0.1:8000) adresini açın. Kayıtlı model ve deney sonuçları açılışta görüntülenir. MNIST'i yüklemek veya yeniden eğitmek isterseniz ilk veri indirme sırasında internet gerekir.

### Yeniden eğitim ve test

```bash
python train.py
python -m unittest discover -s tests -v
```

Terminalde veri boyutları, mimari, epoch sonuçları ve test metrikleri yazdırılır. Yeniden eğitimde `artifacts/model.npz` ve `artifacts/report.json` güncellenir; CPU/BLAS farklılıkları nedeniyle sonuçlar küçük farklılıklar gösterebilir. CSV ve PNG dosyaları teslim edilen deneyin anlık görüntüleridir. CSV ve PNG dosyalarını son kayıtlı deneyden yeniden üretmek için:

```bash
python -m pip install matplotlib
python plot_results.py
```

## Dosya yapısı

```text
.
├── README.md
├── app.py                    # FastAPI uygulaması
├── model.py                  # MLP, ReLU, Softmax, Adam, eğitim/test
├── mnist_data.py             # MNIST yükleme ve normalizasyon
├── train.py                  # Terminalden eğitim ve test
├── plot_results.py           # PNG görselleştirmelerin üretimi
├── requirements.txt          # Uygulama bağımlılıkları
├── KURULUM.bat
├── BASLAT.bat
├── docs/                     # Word ödev raporu
├── data/                     # MNIST otomatik indirilir
├── static/                   # HTML, CSS ve JavaScript
├── tests/test_model.py       # Otomatik testler
└── artifacts/
    ├── model.npz             # Eğitilmiş model ağırlıkları
    ├── report.json           # Tam deney raporu
    ├── epoch_results.csv
    ├── test_results.csv
    ├── predictions.csv
    └── exports/
        ├── egitim_grafikleri.png
        ├── egitim_ornekleri.png
        └── test_tahminleri.png
```

## Veri seti kaynağı

MNIST handwritten digit database — Yann LeCun, Corinna Cortes, Christopher J. C. Burges. Orijinal veri dosyaları repository'ye eklenmemiştir; uygulama ihtiyaç duyduğunda otomatik indirir. Veri seti ve örnek görüntüler [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) lisansıyla ilişkilidir. Ayrıntılar: [VERI_SETI_LISANSI.txt](VERI_SETI_LISANSI.txt).

Bu uygulama eğitim amaçlı ve yerel çalışma ortamı için tasarlanmıştır; internete açık üretim sunucusu olarak kullanılmamalıdır.
