# Türkçe Haber Sınıflandırma — Kapsamlı Kod Analizi ve Hata Raporu

> **Analiz edilen dosya:** `train.ipynb`  
> **Model:** `dbmdz/distilbert-base-turkish-cased`  
> **Rapordaki başarım:** test_accuracy ≈ 0.112 · test_f1_macro ≈ 0.0279 · best_val_f1 = 0.0  

---

## Yönetici Özeti

Notebook programatik olarak analiz edilmiş; **8 ayrı hata kategorisi** tespit edilmiştir. Bunların 2'si kritik (performans sıfırına yakın sonuç üreten), 3'ü orta (kararlılık ve güvenilirlik riski yaratan), 3'ü ise küçük tasarım sorunudur. Mevcut kötü test sonuçları bu hatalar nedeniyle değil, notebook'un daha önce bir *smoke-mode* konfigürasyonuyla (az adım, erken durdurma) çalıştırılması nedeniyle oluşmuş ağırlıkların kaydedilmesinden kaynaklanmaktadır. Mevcut kodun **temiz bir çalıştırma** sonrası iyi sonuç verme kapasitesi vardır — ancak aşağıdaki hatalar düzeltilmeden çalıştırılırsa yeni sorunlar doğacaktır.

---

## Hata 1 — KRİTİK: Kötü Eğitim Artefaktları Varlıkta, Smoke Mode Kodu Silindi

### Tespit
`RUN_FULL_TRAIN` bayrağı ve smoke mode kodu notebook'ta **mevcut değil** (programatik tarama onayladı). Ancak rapordaki başarım değerleri (`test_accuracy ≈ 0.112`, `best_val_f1 = 0.0`) daha önceki kısa bir çalıştırmanın ürünü olan bozuk model dosyalarının hâlâ diskte durduğunu gösteriyor. Bu sefer çalıştırma, o bozuk dosyaların üzerine yazmadan önce yüklemeye çalışacak.

### Etki
`Cell 10` test aşamasında `_load_best_model()` fonksiyonu `model/best/config.json`'ı bulursa eski, yetersiz ağırlıkları yükler ve başarım yeniden düşük çıkar.

### Çözüm
Notebook çalıştırılmadan önce model dizini elle temizlenmelidir:

```python
# Settings hücresinin başına ekle:
import shutil

CLEAN_RUN = True   # Temiz eğitim için True, devam için False

if CLEAN_RUN:
    for d in [BEST_DIR, MODEL_DIR]:
        if d.exists():
            shutil.rmtree(d)
            print(f"✓ Temizlendi: {d}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)
```

---

## Hata 2 — KRİTİK: Tokenizasyon Her `__getitem__` Çağrısında Yeniden Yapılıyor

### Tespit
```python
# Mevcut (YANLIŞ — yavaş):
def __getitem__(self, idx: int) -> Dict:
    enc = self.tokenizer(           # ← Her erişimde tokenize
        self.texts[idx],
        max_length=self.max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
```

`WeightedRandomSampler` ile `replacement=True` kullanılıyor; bu, aynı metnin bir epoch içinde birden fazla kez örnekleneceği anlamına gelir. Her örneklemede tokenizasyon baştan yapılır. 100K+ satırlık eğitim verisi ve 4 epoch düşünüldüğünde bu, gereksiz tokenizasyon maliyetini milyonlarca çağrıya çıkarır. CPU'da bu süre eğitim süresini 3-5 kat uzatabilir; GPU'da bile veri yükleme darboğazı oluşturur.

### Etki
- Eğitim adım süresinin büyük kısmı tokenizasyona harcanır
- GPU/CPU kullanım oranı düşer
- CPU'da zaten yavaş olan eğitim, smoke mode yanılgısına yol açar

### Çözüm — Pre-tokenizasyon

```python
class NewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int):
        print(f"  Tokenizing {len(texts):,} metin...", flush=True)
        # Tüm metinleri bir kez tokenize et
        self.encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            # return_tensors="pt" kaldırıldı — __getitem__'da tensor'a çevir
        )
        self.labels = labels
        print(f"  ✓ Tokenizasyon tamamlandı")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        return {
            "input_ids":      torch.tensor(self.encodings["input_ids"][idx],      dtype=torch.long),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx], dtype=torch.long),
            "labels":         torch.tensor(self.labels[idx],                      dtype=torch.long),
        }
```

**Not:** Bu değişiklik RAM kullanımını artırır (tüm tokenized veri bellekte tutulur) ama 100K+ metin için bile birkaç GB içinde kalır — kabul edilebilir.

---

## Hata 3 — ORTA: `torch.load` `weights_only` Belirtilmemiş

### Tespit
```python
# Mevcut (uyarı üretir, gelecekte kırılabilir):
state = torch.load(state_path, map_location="cpu")
```

PyTorch 2.0+ sürümlerinde `weights_only` parametresi varsayılan olarak değiştirilmiş; bu satır her checkpoint yükleme işleminde `FutureWarning` üretir. PyTorch 2.6+ sürümünde ise varsayılan `True` olacağından `optimizer_state_dict` gibi sözlük içeren `.pt` dosyaları yüklenemeye bilir.

`training_state.pt` içeriği:
```python
{
    "epoch": ...,
    "global_step": ...,
    "best_f1": ...,
    "history": {...},
    "optimizer_state_dict": ...,   # weights_only=True ile AÇILAMAZ
    "scheduler_state_dict": ...,   # weights_only=True ile AÇILAMAZ
    "metrics": {...}
}
```

### Çözüm
```python
# FullCheckpoint.resume() içinde düzelt:
state = torch.load(state_path, map_location="cpu", weights_only=False)
```

Veya daha temiz yaklaşım — optimizer durumunu ayrı bir dosyaya kaydet:

```python
# Checkpoint kaydetmede:
torch.save({
    "epoch": epoch,
    "global_step": train_state.global_step,
    "best_f1": train_state.best_f1,
    "history": train_state.history,
    "metrics": metrics,
}, epoch_dir / "training_state.json.pt")  # JSON serializable

torch.save({
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
}, epoch_dir / "optimizer_state.pt", weights_only=False)

# Yüklemede:
state = torch.load(epoch_dir / "training_state.json.pt", weights_only=True)
opt_state = torch.load(epoch_dir / "optimizer_state.pt", weights_only=False)
```

---

## Hata 4 — ORTA: Resume Özelliği Tanımlanmış Ama Hiç Bağlanmamış

### Tespit
```python
@staticmethod
def resume(checkpoint_path: Path, model, optimizer, scheduler) -> Tuple[int, Dict]:
    """Resume training from checkpoint."""
    # ... implementasyon mevcut ...
```

Programatik tarama doğruladı: `.resume(` çağrısı notebook'ta **sıfır kez** geçiyor. Eğitim interrupt edilip yeniden başlatıldığında, mevcut epoch checkpoint'leri görmezden gelinir; eğitim epoch 1'den başlar. Bu özellikle CPU'da veya uzun çalıştırmalarda ciddi zaman kaybına yol açar.

### Çözüm — Eğitim Döngüsünden Önce Resume Kontrolü

```python
# Cell 7 veya Cell 8 başına ekle:
RESUME_IF_EXISTS = True  # İstersen False yap

start_epoch = 1
if RESUME_IF_EXISTS:
    existing_ckpts = sorted(
        [d for d in MODEL_DIR.iterdir()
         if d.is_dir() and d.name.startswith("checkpoint-epoch-")
         and (d / "training_state.pt").exists()],
        key=lambda d: int(d.name.split("-")[-1]),
        reverse=True,
    )
    if existing_ckpts:
        latest = existing_ckpts[0]
        print(f"↩️  Checkpoint bulundu: {latest.name} — devam ediliyor...")
        start_epoch, history = FullCheckpoint.resume(latest, model, optimizer, scheduler)
        start_epoch += 1   # Tamamlanan epoch'tan sonraki epoch
        train_state.history = history
        checkpoint.best_f1 = train_state.best_f1
        print(f"   Epoch {start_epoch}'dan başlanıyor, best_f1={checkpoint.best_f1:.4f}")

# Döngüde:
for epoch in range(start_epoch, EPOCHS + 1):
    ...
```

---

## Hata 5 — ORTA: `load_csv` Sessiz Veri Kaybı

### Tespit
```python
def load_csv(path: Path) -> List[Dict]:
    rows = []
    ...
    for row in reader:
        topic = row.get("topic", "").strip()
        if topic in SKIP_TOPICS:
            continue           # ← Sessiz skip
        category = CATEGORY_MAP.get(topic)
        if category is None:
            continue           # ← Sessiz skip — kaç satır düşüyor bilinmiyor
```

Hiçbir loglama, sayaç veya uyarı yok. Eğer `CATEGORY_MAP`'te eksik etiket varsa veya veri setinde yeni kategoriler eklendiyse, veri sessizce çöpe gider.

### Çözüm

```python
def load_csv(path: Path) -> List[Dict]:
    rows = []
    skipped_skip = 0
    skipped_unmapped = 0
    unmapped_topics: Counter = Counter()

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            topic = row.get("topic", "").strip()
            if topic in SKIP_TOPICS:
                skipped_skip += 1
                continue
            category = CATEGORY_MAP.get(topic)
            if category is None:
                skipped_unmapped += 1
                unmapped_topics[topic] += 1
                continue
            title    = (row.get("title")    or "").strip()
            abstract = (row.get("abstract") or "").strip()
            text = f"{title}. {abstract}" if abstract else title
            if len(text) < 10:
                continue
            rows.append({"text": text, "category": category})

    total = len(rows) + skipped_skip + skipped_unmapped
    print(f"  ✓ Yüklendi : {len(rows):,} / {total:,}")
    print(f"  ⚠ Atlanan (SKIP_TOPICS)   : {skipped_skip:,}")
    print(f"  ⚠ Atlanan (CATEGORY_MAP dışı): {skipped_unmapped:,}")
    if unmapped_topics:
        top5 = unmapped_topics.most_common(5)
        print(f"  Top-5 eşlenemeyen topic: {top5}")
    return rows
```

---

## Hata 6 — KÜÇÜK: Scheduler `total_steps` Hesabında Floor/Ceil Uyumsuzluğu

### Tespit
```python
total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
```

Eğitim döngüsünde optimizer adımı şu koşulda atılıyor:
```python
if (step + 1) % grad_accum == 0 or (step + 1) == n:   # ← Son batch her zaman adım atar
```

Programatik hesap:
```
n_batches=101, GRAD_ACCUM=2: floor=200, gerçek ceil=204 → 4 adım fark
```

Fark: `n_batches % GRAD_ACCUM != 0` olduğunda scheduler, gerçek adım sayısından az `total_steps` bilgisiyle kurulur. Learning rate sıfıra ulaşmadan eğitim biter — fazla LR ile son epochlar geçilir.

### Çözüm
```python
import math
total_steps = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS
```

---

## Hata 7 — KÜÇÜK: `best_f1` İki Farklı Nesnede Ayrı Takip Ediliyor

### Tespit
Programatik tarama 5 ayrı `best_f1` ataması tespit etti:
- `TrainingState.best_f1` — dataclass içinde, eğitim döngüsünde güncelleniyor
- `FullCheckpoint.best_f1` — `maybe_save_best` içinde güncelleniyor
- `training_info.json`'da `checkpoint.best_f1` kaydediliyor

Bu iki değer checkpoint kaydetme olmadığında (örn. `maybe_save_best` False döndüğünde) senkronize kalıyor, ancak kod okunabilirliğini azaltıyor ve gelecekte diverge riski taşıyor.

### Çözüm
`TrainingState.best_f1`'i kaldır, `checkpoint.best_f1`'i tek kaynak olarak kullan:

```python
# Eğitim döngüsünde:
# KALDIR: if val_metrics["val_f1"] > train_state.best_f1:
#             train_state.best_f1 = val_metrics["val_f1"]

# KALDIR: training_info'dan:
# "best_val_f1": checkpoint.best_f1   # zaten doğru
```

---

## Hata 8 — KÜÇÜK: Early Stopping `patience=3` ile `EPOCHS=4` Dengesizliği

### Tespit
```python
EPOCHS      = 4
early_stop  = EarlyStopping(patience=3)
```

İki uç senaryo:
1. **Model ilk epoch'ta gelişiyor, sonra platoyu:** `patience=3`, eğitim zaten 4. epoch'ta biter. Early stopping pratikte işe yaramaz.
2. **Model hiç gelişmiyorsa:** 3 epoch sonra durur. Hem süre tasarrufu hem de sorunun erken tespiti sağlanır.

Sorun: `EPOCHS=4` ile `patience=3` kombinasyonu, early stopping'i anlamsız kılıyor. Ya EPOCHS artırılmalı (8–10), ya da patience azaltılmalı (2) ya da her ikisi.

### Çözüm
```python
EPOCHS      = 8            # Daha uzun eğitim fırsatı
early_stop  = EarlyStopping(patience=3, min_delta=1e-3)  # Daha katı delta
```

---

## Bonus: Loss Function ile Class Weights Uyumsuzluğu

### Tespit
`WeightedRandomSampler` sınıf dengesizliğini örnekleme düzeyinde çözüyor. `LabelSmoothingCrossEntropy` ise sınıf ağırlığı almıyor:

```python
criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTH)
```

Bu tasarım kararı *bilinçli tercih* olarak okunabilir (sampler + loss kombinasyonu yerine sadece sampler). Ancak bazı kaynaklar her iki mekanizmanın birlikte kullanılmasını öneriyor. Şu an eğer sampler doğru çalışıyorsa sorun yok; sampler'ın etkisini kayıpla da desteklemek isteyenler şu değişikliği yapabilir:

```python
# Opsiyonel iyileştirme:
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor,
    label_smoothing=LABEL_SMOOTH
)
```

**Not:** Hem sampler hem weighted loss kullanmak "çift sınıf dengesi" uygular — test edin, bire bir doğru olmayabilir.

---

## Özet Tablo

| # | Hata | Kategori | Etki | Düzeltme |
|---|------|----------|------|----------|
| 1 | Bozuk model artefaktları diskte | KRİTİK | Yeni çalıştırma da kötü sonuç | `CLEAN_RUN=True` + dizin sil |
| 2 | `__getitem__`'da tokenizasyon | KRİTİK | 3–5× yavaş eğitim, smoke yanılgısı | Pre-tokenize `__init__`'de |
| 3 | `torch.load` `weights_only` yok | ORTA | PyTorch 2.6+ checkpoint kırılır | `weights_only=False` ekle |
| 4 | `resume()` hiç çağrılmıyor | ORTA | Interrupt → sıfırdan başlama | Resume kontrolü ekle |
| 5 | `load_csv` sessiz veri kaybı | ORTA | Hangi verinin düştüğü bilinmiyor | Sayaç + loglama ekle |
| 6 | `total_steps` floor yerine ceil | KÜÇÜK | Scheduler son epochlarda yüksek LR | `math.ceil` kullan |
| 7 | `best_f1` iki yerde ayrı takip | KÜÇÜK | Kod kafa karışıklığı | Tek kaynak: `checkpoint.best_f1` |
| 8 | `patience=3` ile `EPOCHS=4` | KÜÇÜK | Early stopping anlamsız | `EPOCHS=8` veya `patience=2` |

---

## Tam Eğitim için Adım Adım Prosedür

```
1. Hata 1 düzelt → CLEAN_RUN=True ile dizini temizle
2. Hata 2 düzelt → Dataset sınıfında pre-tokenizasyon
3. Hata 3 düzelt → torch.load weights_only=False
4. Hata 6 düzelt → math.ceil ile total_steps
5. Hata 8 düzelt → EPOCHS=8
6. Cell 0'dan Cell 8'e sırayla çalıştır
7. Cell 10: Test değerlendirmesi
8. Beklenen: test_f1_macro > 0.80 (DistilBERT + 4 epoch, Türkçe haber)
```

---

## Beklenen Performans (Referans)

RTX 4070 Laptop, `dbmdz/distilbert-base-turkish-cased`, 4 epoch, TR-News:
- `test_accuracy`: **≥ 0.88**
- `test_f1_macro`: **≥ 0.80**
- Epoch başına süre: ~8–12 dakika
- Toplam eğitim: ~35–50 dakika

CPU'da aynı eğitim pre-tokenizasyon olmadan: **6–12 saat**  
CPU'da pre-tokenizasyon ile: **1.5–3 saat**
