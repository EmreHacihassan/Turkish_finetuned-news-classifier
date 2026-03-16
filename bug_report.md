# train.ipynb — Kapsamlı Kod Kusur Analiz Raporu

**Proje:** Türkçe Haber Sınıflandırma — DistilBERT Fine-Tuning  
**Model:** `dbmdz/distilbert-base-turkish-cased`  
**Donanım:** RTX 4070 Laptop 8 GB VRAM  
**Analiz Tarihi:** 2026-03-15

---

## 1. Yönetici Özeti

| Önem Seviyesi | Adet |
|---|:---:|
| 🔴 KRİTİK | 7 |
| 🟠 YÜKSEK | 7 |
| 🟡 ORTA | 5 |
| 🟢 DÜŞÜK | 1 |
| **TOPLAM** | **20** |

---

### Tüm Kusurlar — Hızlı Başvuru

| # | Önem | Cell | Başlık | Kategori |
|---|---|---|---|---|
| B-01 | 🔴 KRİTİK | Cell 13 | `__getitem__`'da her erişimde on-the-fly tokenizasyon | Performans |
| B-02 | 🔴 KRİTİK | Cell 6/17 | GRAD_ACCUM stale kernel değeri (2 → 4) | Doğruluk |
| B-03 | 🔴 KRİTİK | Sanity Cell | Sanity check backward'ı AMP scaler olmadan çalıştırıyor | Doğruluk |
| B-04 | 🔴 KRİTİK | Cell 17 | `TrainingState.global_step` hiç güncellenmiyor | Checkpoint |
| B-05 | 🔴 KRİTİK | Cell 17 | `FullCheckpoint.resume()` hiç çağrılmıyor | Checkpoint |
| B-06 | 🔴 KRİTİK | Cell 17 | `checkpoint.best_f1` resume sonrası 0'a sıfırlanıyor | Checkpoint |
| B-07 | 🔴 KRİTİK | Cell 19 | NaN tespiti birikmiş gradyanları imha ediyor | Doğruluk |
| B-08 | 🟠 YÜKSEK | Cell 25/27 | `dir()` ile değişken varlık kontrolü (`globals()` olmalı) | Mantık Hatası |
| B-09 | 🟠 YÜKSEK | Cell 19 | `evaluate()` fonksiyonunda `autocast` eksik | Performans |
| B-10 | 🟠 YÜKSEK | Cell 17 | Scaler state checkpoint'a kaydedilmiyor | Checkpoint |
| B-11 | 🟠 YÜKSEK | Cell 17 | `torch.load` `weights_only` parametresi eksik | Güvenlik |
| B-12 | 🟠 YÜKSEK | Cell 13 | `pin_memory=True` + `num_workers=0` çelişkisi | Performans |
| B-13 | 🟠 YÜKSEK | Cell 17/19 | Çift F1 takibi: `checkpoint.best_f1` vs `train_state.best_f1` | Mantık Hatası |
| B-14 | 🟠 YÜKSEK | Cell 23 | Test metni indeks hesabı kırılgan yapı | Doğruluk |
| B-15 | 🟡 ORTA | Cell 17 | `total_steps` hesabında floor division hata payı | Doğruluk |
| B-16 | 🟡 ORTA | Cell 17 | `WARMUP_RATIO=0.06` ama çıktı %10 gösteriyor | Doğruluk |
| B-17 | 🟡 ORTA | Cell 29 | `predict()` tokenizer'ı outer scope'tan alıyor | Taşınabilirlik |
| B-18 | 🟡 ORTA | Cell 6 | logging seviyesi `WARNING`: `logger.info` çağrıları kaybolur | İzleme |
| B-19 | 🟡 ORTA | Cell 10 | title + abstract birleştirme çift nokta üretebilir | Veri Kalitesi |
| B-20 | 🟢 DÜŞÜK | Cell 25 | Confusion matrix renk eşiği global max'a bağlı | Görselleştirme |

---

## 2. 🔴 KRİTİK Seviye Kusurlar (B-01 → B-07)

Bu kusurlar eğitim performansını doğrudan mahveder, yanlış sonuçlar üretir veya checkpoint sistemini tamamen işlevsiz kılar. Eğitime başlamadan önce mutlaka giderilmelidir.

---

### B-01 — `__getitem__`'da her erişimde on-the-fly tokenizasyon
**Cell:** Cell 13 | **Kategori:** Performans

**Sorun:** `NewsDataset.__getitem__` her çağrıldığında tek bir örneği tokenize eder. `BATCH_SIZE=32` olan bir loader, her batch için 32 ayrı tokenizer çağrısı yapar. `NUM_WORKERS=0` (Windows) olduğundan bu işlem GPU beklediği süre boyunca CPU'da seri yürütür. Sonuç: GPU %60-80 oranında boşta kalır; tek epoch saatler sürer. Kullanıcının yaşadığı **660 dakikalık beklemenin temel nedeni** budur.

**Hatalı Kod:**
```python
def __getitem__(self, idx: int) -> Dict:
    enc = self.tokenizer(          # Her erişimde çalışır!
        self.texts[idx],
        max_length=self.max_len, padding='max_length', ...)
```

**Düzeltme:**
```python
# __init__ içinde tüm dataset'i bir kerede tokenize et:
def __init__(self, texts, labels, tokenizer, max_len):
    print(f"  Tokenizing {len(texts):,} örnek...", end="", flush=True)
    t0 = time.time()
    enc = tokenizer(
        texts,
        max_length=max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
    )
    self.input_ids      = enc['input_ids']       # (N, max_len) — RAM'de tutulur
    self.attention_mask = enc['attention_mask']  # (N, max_len)
    self.labels         = torch.tensor(labels, dtype=torch.long)
    print(f" ✓ {time.time()-t0:.1f}s")

def __getitem__(self, idx: int) -> Dict:
    # Tokenizasyon yok — sadece tensor index erişimi (ns seviyesinde hız)
    return {
        "input_ids":      self.input_ids[idx],
        "attention_mask": self.attention_mask[idx],
        "labels":         self.labels[idx],
    }
```

> **Not:** ~200K örnek × 256 token × 2 tensor × 4 byte ≈ ~400 MB RAM. Sorunsuz çalışır.

---

### B-02 — GRAD_ACCUM stale kernel değeri (Cell 6'da 2, runtime'da 4)
**Cell:** Cell 6 / Cell 17 | **Kategori:** Doğruluk

**Sorun:** Cell 6'da `GRAD_ACCUM=2` tanımlanmış. Ancak kullanıcının çıktısı `"Grad Accum: 4"` gösteriyor. Notebook'un önceki versiyonunda `GRAD_ACCUM=4` olan bir hücre çalıştırılmış ve kernel yeniden başlatılmadan devam edilmiş. Stale değer; scheduler adım hesabını (12,822 adım → gerçekte farklı), warmup oranını ve efektif batch boyutunu yanlış gösterir. Tüm training metrikleri güvenilmez hale gelir.

**Hatalı Kod:**
```python
# Cell 6:
GRAD_ACCUM = 2   # kod bu değeri tanımlıyor

# Cell 17 çıktısı:
# Grad Accum     : 4   <-- YANLIŞ, stale kernel değeri
# total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
# Hangi GRAD_ACCUM kullanıldığı belirsiz
```

**Düzeltme:**
```python
# Çözüm 1: Kernel → Restart & Run All (her değişiklik sonrası zorunlu)

# Çözüm 2 (isteğe bağlı): Cell 6'ya koruyucu assert ekle
GRAD_ACCUM = 2
assert GRAD_ACCUM == 2, f"Stale kernel! GRAD_ACCUM={GRAD_ACCUM}"
```

---

### B-03 — Sanity check backward'ı USE_AMP bypass ederek çalışıyor
**Cell:** Sanity Check Cell | **Kategori:** Doğruluk

**Sorun:** Sanity check kodu, `USE_AMP=True` olsa bile düz `loss.backward()` kullanıyor. Gerçek training `scaler.scale(loss).backward()` kullanıyor. Bu iki akış birbirinden farklı davrandığından sanity check'in "temiz" geçmesi, gerçek training'in de temiz çalışacağını garanti etmez. Özellikle float16 overflow'larını yakalamaz. Ayrıca `optimizer.step()` hiç çağrılmadan `zero_grad()` çağrılıyor.

**Hatalı Kod:**
```python
loss.backward()                           # Scaler yok!
torch.nn.utils.clip_grad_norm_(...)
optimizer.zero_grad(set_to_none=True)     # step() hiç çağrılmıyor
```

**Düzeltme:**
```python
if scaler:
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    scaler.step(optimizer)
    scaler.update()
else:
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

---

### B-04 — `TrainingState.global_step` hiçbir yerde güncellenmiyor
**Cell:** Cell 17 | **Kategori:** Checkpoint

**Sorun:** `TrainingState` dataclass'ında `global_step=0` başlangıç değeriyle tanımlanmış. `run_epoch` veya ana döngü içinde bu değer hiç artırılmıyor. Checkpoint'e kaydedilen training state her epoch'ta `global_step=0` içeriyor. Resume yapıldığında scheduler hangi adımdan devam edeceğini bilemez, warmup yanlış hesaplanır.

**Hatalı Kod:**
```python
@dataclass
class TrainingState:
    global_step: int = 0   # hiç artırılmıyor

# run_epoch veya training loop içinde:
# train_state.global_step += 1   <-- YOK
```

**Düzeltme:**
```python
# run_epoch içinde, her optimizer.step() sonrasına ekle:
if (step + 1) % grad_accum == 0 or (step + 1) == n:
    scaler.step(optimizer)       # mevcut kod
    train_state.global_step += 1  # EKLE
```

---

### B-05 — `FullCheckpoint.resume()` statik metod olarak tanımlı ama hiç çağrılmıyor
**Cell:** Cell 17 | **Kategori:** Checkpoint

**Sorun:** Resume mekanizması tasarlanmış ancak training loop'una entegre edilmemiş. Eğitim yarıda kesilip yeniden başlatıldığında kod sıfırdan başlar: model ImageNet ağırlıklarından fine-tune edilir, history sıfırlanır, `best_f1` sıfırlanır. Checkpoint'e harcanan tüm disk I/O tamamen boşa gider.

**Hatalı Kod:**
```python
class FullCheckpoint:
    @staticmethod
    def resume(...):  # tanımlı ama...
        ...

# Ana döngüde:
for epoch in range(1, EPOCHS + 1):   # resume çağrısı YOK
    ...
```

**Düzeltme:**
```python
# Cell 17 sonuna ekle (scaler init'ten sonra):
RESUME_FROM = None  # veya Path('model/checkpoint-epoch-2')
start_epoch = 1

if RESUME_FROM and Path(RESUME_FROM).exists():
    start_epoch, loaded_history = FullCheckpoint.resume(
        Path(RESUME_FROM), model, optimizer, scheduler
    )
    train_state.history = loaded_history
    start_epoch += 1          # sonraki epoch'tan devam et
    checkpoint.best_f1 = train_state.best_f1  # B-06 ile birlikte düzelt

# Training loop:
for epoch in range(start_epoch, EPOCHS + 1):
    ...
```

---

### B-06 — `checkpoint.best_f1` resume sonrasında her zaman 0.0'a sıfırlanıyor
**Cell:** Cell 17 | **Kategori:** Checkpoint

**Sorun:** `FullCheckpoint.__init__` `self.best_f1=0.0` ile başlatılıyor. `maybe_save_best()` bu değeri karşılaştırma için kullanıyor. Resume sırasında `train_state.best_f1` checkpoint'ten yüklense bile `checkpoint.best_f1` sıfır kalıyor. Sonuç: resume sonrası ilk epoch, ne kadar kötü olursa olsun "en iyi model" olarak kaydedilir ve önceki gerçek en iyi modelin üzerine yazılır.

**Hatalı Kod:**
```python
class FullCheckpoint:
    def __init__(self, ...):
        self.best_f1 = 0.0   # Her __init__'te sıfırlanır

# resume() train_state.best_f1'i günceller
# ama checkpoint.best_f1'i ASLA güncellemez
```

**Düzeltme:**
```python
# B-05 fix'iyle birlikte, resume() sonrasına ekle:
start_epoch, loaded_history = FullCheckpoint.resume(...)
checkpoint.best_f1 = train_state.best_f1   # SYNC — kritik
```

---

### B-07 — NaN/Inf tespiti, gradient accumulation ortasında birikmiş gradyanları imha ediyor
**Cell:** Cell 19 | **Kategori:** Doğruluk

**Sorun:** NaN tespit edildiğinde kod `optimizer.zero_grad()` çağırıp `continue` yapıyor. Bu, o ana kadar biriktirilmiş **geçerli** gradyanları tamamen siliyor. Örnek: `GRAD_ACCUM=4`, adım 3'te NaN gelirse adım 1 ve 2'nin gradyanları kaybolur. Doğru yaklaşım sadece mevcut batch'in katkısını yoksaymak ve birikimi sürdürmektir.

**Hatalı Kod:**
```python
if not torch.isfinite(loss):
    failed += 1
    optimizer.zero_grad()   # 1-2 adımın birikmiş gradyanı silindi!
    continue
```

**Düzeltme:**
```python
if not torch.isfinite(loss):
    logger.warning(f"NaN/Inf loss step {step}, bu batch atlanıyor")
    failed += 1
    # zero_grad() ÇAĞIRMA — birikimi koru
    continue

# zero_grad() sadece optimizer adımında çağrılır (mevcut mantık zaten doğru orada)
```

---

## 3. 🟠 YÜKSEK Seviye Kusurlar (B-08 → B-14)

Bu kusurlar sessiz yanlış davranışa, performans kayıplarına veya checkpoint sisteminin güvenilmezliğine yol açar.

---

### B-08 — `dir()` ile değişken varlık kontrolü (`globals()` olmalı)
**Cell:** Cell 25 / Cell 27 | **Kategori:** Mantık Hatası

**Sorun:** Cell 25 ve 27'de `'all_preds' not in dir()` kullanılıyor. `dir()` mevcut nesnenin attribute'larını döndürür; global değişkenleri güvenilir şekilde kontrol etmez. Jupyter'ın scope'una bağlı olarak `all_preds` var olsa bile "yok" diyebilir. Cell 31 doğru şekilde `globals().get()` kullanıyor — tutarsızlık var.

**Hatalı Kod:**
```python
if 'all_preds' not in dir() or len(all_preds) == 0:   # YANLIŞ
    print("Önce Cell 10 çalıştırın")
```

**Düzeltme:**
```python
if 'all_preds' not in globals() or len(all_preds) == 0:   # DOĞRU
    print("Önce Cell 10 çalıştırın")
```

---

### B-09 — `evaluate()` fonksiyonunda `autocast` eksik — validasyon gereksiz yavaş
**Cell:** Cell 19 | **Kategori:** Performans

**Sorun:** `run_epoch()` `autocast('cuda', dtype=torch.float16)` kullanıyor. `evaluate()` ise düz `torch.no_grad()` ile float32'de çalışıyor. Float32 validasyon, float16'ya göre 1.5–2x daha yavaş. ~200K val seti için her epoch'ta gözle görülür ek süre demektir. Ayrıca train ve val loss değerleri farklı precision'da hesaplandığından karşılaştırma anlamlılığı azalır.

**Hatalı Kod:**
```python
def evaluate(model, loader, criterion, device):
    with torch.no_grad():
        outputs = model(...)   # float32, yavaş
```

**Düzeltme:**
```python
def evaluate(model, loader, criterion, device):
    ctx = autocast('cuda', dtype=torch.float16) if USE_AMP else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        outputs = model(...)   # float16, hızlı
```

---

### B-10 — AMP GradScaler state checkpoint'a kaydedilmiyor
**Cell:** Cell 17 | **Kategori:** Checkpoint

**Sorun:** `FullCheckpoint.save_epoch()` optimizer ve scheduler state'ini kaydediyor ama `scaler.state_dict()`'i kaydetmiyor. Resume sonrasında scaler yeni bir `GradScaler()` olarak sıfırlanır. İç loss scale faktörü (training boyunca optimize edilmiş değer, genellikle 65536'dan başlar ve adapte olur) sıfırlanır. Resume sonrası ilk birkaç adımda unstable training'e yol açabilir.

**Hatalı Kod:**
```python
training_state = {
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
    # scaler.state_dict()  <-- YOK
}
```

**Düzeltme:**
```python
training_state = {
    "optimizer_state_dict":  optimizer.state_dict(),
    "scheduler_state_dict":  scheduler.state_dict(),
    "scaler_state_dict":     scaler.state_dict() if scaler else None,  # EKLE
}

# resume() içinde:
if state.get("scaler_state_dict") and scaler:
    scaler.load_state_dict(state["scaler_state_dict"])
```

---

### B-11 — `torch.load` `weights_only` parametresi eksik
**Cell:** Cell 17 | **Kategori:** Güvenlik

**Sorun:** PyTorch 2.0+ sürümlerinde `torch.load()` için `weights_only=False` varsayılan değeri `FutureWarning` veriyor. Arbitrary pickle deserializasyonu güvenlik riski taşır. Model dosyaları üçüncü taraftan geliyorsa (HuggingFace cache dahil) zararlı pickle payload'ı çalıştırılabilir.

**Hatalı Kod:**
```python
state = torch.load(state_path, map_location="cpu")
# FutureWarning: weights_only=False is deprecated
```

**Düzeltme:**
```python
# Sadece tensor/dict içeriyorsa (güvenli):
state = torch.load(state_path, map_location="cpu", weights_only=True)

# Optimizer state gibi non-tensor objeler içeriyorsa:
state = torch.load(state_path, map_location="cpu", weights_only=False)
```

---

### B-12 — `pin_memory=True` + `num_workers=0` çelişkisi
**Cell:** Cell 13 | **Kategori:** Performans

**Sorun:** Windows'ta `NUM_WORKERS=0` olarak ayarlanmış. `pin_memory=True` ana process'te page-locked bellek allocasyonu yapar. `num_workers=0` ile veri zaten main thread'de hazırlanıyor; `pin_memory` ek CPU-RAM bant genişliği tüketir, non-blocking GPU transfer avantajı sağlamaz. Bazı PyTorch versiyonlarında bu kombinasyon uyarı da verebilir.

**Hatalı Kod:**
```python
train_loader = DataLoader(
    ...,
    num_workers=NUM_WORKERS,    # Windows'ta 0
    pin_memory=cuda_available,  # True ama num_workers=0 ile gereksiz
)
```

**Düzeltme:**
```python
train_loader = DataLoader(
    ...,
    num_workers=NUM_WORKERS,
    pin_memory=(cuda_available and NUM_WORKERS > 0),  # DÜZELT
)
```

---

### B-13 — Çift F1 takibi: `checkpoint.best_f1` ve `train_state.best_f1` senkronize değil
**Cell:** Cell 17 / Cell 19 | **Kategori:** Mantık Hatası

**Sorun:** `checkpoint.best_f1` (`maybe_save_best`'te kullanılır) ve `train_state.best_f1` (checkpoint'e kaydedilir) iki ayrı değişken. `maybe_save_best` `checkpoint.best_f1`'i günceller ama `train_state.best_f1`'i güncellemez; training loop ise `train_state.best_f1`'i günceller. Zamanla ikisi ayrışır. Resume sonrası `checkpoint.best_f1=0.0` olduğundan her epoch "best model" olarak kaydedilir.

**Hatalı Kod:**
```python
checkpoint.best_f1     # maybe_save_best tarafından güncellenir
train_state.best_f1   # training loop tarafından güncellenir
# İkisi birbirinden bağımsız — senkronizasyon kodu YOK
```

**Düzeltme:**
```python
# Tek kaynak: sadece checkpoint.best_f1 kullan
# training loop'ta:
if val_metrics["val_f1"] > checkpoint.best_f1:
    checkpoint.best_f1 = val_metrics["val_f1"]
# train_state.best_f1'i tamamen kaldır veya checkpoint ile sürekli sync et
```

---

### B-14 — Test metni indeks hesabı, batch boyutu sapmasına karşı kırılgan
**Cell:** Cell 23 | **Kategori:** Doğruluk

**Sorun:** `_bs = BATCH_SIZE * 2` değişkeni `test_loader`'ın `batch_size` parametresiyle aynı değerde. `start_idx = i * _bs` hesabı tüm batch'lerin tam dolu olduğunu varsayıyor. Ancak son batch genellikle daha küçüktür. Eğer herhangi bir batch exception ile atlanırsa indeksler kayar ve `all_texts_test` ile `all_preds` uyumsuz hale gelir.

**Hatalı Kod:**
```python
_bs = BATCH_SIZE * 2
for i, batch in enumerate(test_loader):
    ...
    start_idx = i * _bs                              # sabit adım varsayımı
    end_idx   = min(start_idx + _bs, len(test_texts))
    all_texts_test.extend(test_texts[start_idx:end_idx])
```

**Düzeltme:**
```python
# Güvenli yol: her batch'in gerçek boyutunu kullan
text_cursor = 0
for batch in test_loader:
    batch_actual_size = batch["input_ids"].size(0)
    all_texts_test.extend(test_texts[text_cursor:text_cursor + batch_actual_size])
    text_cursor += batch_actual_size
    ...
```

---

## 4. 🟡 ORTA Seviye Kusurlar (B-15 → B-19)

---

### B-15 — `total_steps` floor division hata payı — son batch eksik sayılır
**Cell:** Cell 17 | **Kategori:** Doğruluk

**Sorun:** `total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS` ifadesi, `len(train_loader)`'ın `GRAD_ACCUM`'a tam bölünmediği durumlarda son birkaç batch'i scheduler hesabından dışarıda bırakır. Örnek: 3207 batch, `GRAD_ACCUM=2` → `(3207 // 2) * 4 = 6412` ama gerçekte `ceil(3207/2) * 4 = 6416`. Her epoch'ta 1 optimizer adımı scheduler'dan gizlenir.

**Hatalı Kod:**
```python
total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
# 3207 // 2 = 1603  (son 1 batch dışarıda kalır)
```

**Düzeltme:**
```python
import math
total_steps = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS
```

---

### B-16 — `WARMUP_RATIO=0.06` ama kullanıcı çıktısı %10 gösteriyor
**Cell:** Cell 17 | **Kategori:** Doğruluk

**Sorun:** Cell 6'da `WARMUP_RATIO=0.06` (6%) tanımlı. Kullanıcı çıktısı `"Warmup adımı: 1,282 (%10)"` gösteriyor. Bu B-02 ile aynı kök nedeni paylaşıyor: kernel'de `WARMUP_RATIO` ve `GRAD_ACCUM`'ın stale değerleri var. Ayrıca `0.06` zaten BERT-tipi modeller için önerilen %10'un altında; değerin kendisi de güncellenmeli.

**Hatalı Kod:**
```python
WARMUP_RATIO = 0.06   # 6% — BERT fine-tuning önerisi %10'un altında
# Kernel'de stale 0.10 değeri çalışıyor olabilir
```

**Düzeltme:**
```python
WARMUP_RATIO = 0.10   # BERT fine-tuning standart değeri
# Sonra mutlaka: Kernel → Restart & Run All
```

---

### B-17 — `predict()` tokenizer'ı outer scope'tan alıyor — bağımsız çalışamaz
**Cell:** Cell 29 | **Kategori:** Taşınabilirlik

**Sorun:** `predict()` fonksiyonu global `tokenizer` değişkenine bağımlı. Kullanıcı modeli farklı bir session'da yükleyip `predict()` kullanmak isterse tokenizer'ı ayrıca yüklemeyi hatırlaması gerekir. `_load_best_model()` tokenizer'ı döndürmüyor, sadece modeli döndürüyor. Üretim ortamında yanlış tokenizer ile doğru token ID'leri alınır ancak farklı vocabulary mapping nedeniyle sessiz yanlış tahminler üretilir.

**Hatalı Kod:**
```python
def predict(text: str):
    enc = tokenizer(text, ...)   # global tokenizer'a bağımlı
    logits = best_model(**enc).logits
```

**Düzeltme:**
```python
def predict(text: str, model, tokenizer) -> Tuple[str, float, Dict]:
    """Bağımsız çalışabilen predict fonksiyonu."""
    enc = tokenizer(
        text, max_length=MAX_LEN,
        padding='max_length', truncation=True, return_tensors='pt'
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
    probs   = torch.softmax(logits, dim=-1).squeeze()
    pred_id = probs.argmax().item()
    all_probs = {id2cat[i]: round(probs[i].item(), 4) for i in range(num_labels)}
    return id2cat[pred_id], probs[pred_id].item(), all_probs
```

---

### B-18 — logging seviyesi `WARNING`: `logger.info` çağrıları sessizce kayboluyor
**Cell:** Cell 6 | **Kategori:** İzleme

**Sorun:** Cell 6'da `logging.basicConfig(level=logging.WARNING)` set edilmiş. Cell 19'da `logger.info("Eğitim başlıyor...")` ve `logger.info("Device: ...")` çağrıları var. `WARNING` seviyesi `INFO` mesajlarını göstermez. Eğitim başladığında başlangıç bilgisi ekrana yansımaz; debug sırasında trainer davranışı izlenemez.

**Hatalı Kod:**
```python
logging.basicConfig(level=logging.WARNING, ...)  # INFO mesajları görünmez

# Cell 19'da:
logger.info("Eğitim başlıyor...")   # asla görünmez
logger.info(f"Device: {device}...")  # asla görünmez
```

**Düzeltme:**
```python
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

# Veya sadece kendi logger'ını yükselt:
logger = logging.getLogger("news_train")
logger.setLevel(logging.INFO)
```

---

### B-19 — title + abstract birleştirme çift nokta ve çift boşluk üretebilir
**Cell:** Cell 10 | **Kategori:** Veri Kalitesi

**Sorun:** `load_csv`'de `text = f"{title}. {abstract}"` kullanılıyor. Title zaten nokta ile bitiyorsa (örn. `"Erdoğan konuştu."`) sonuç `"Erdoğan konuştu.. Abstract metni"` olur. Title boşlukla bitiyorsa fazladan boşluk eklenir. Tokenizer bu gürültüyü işler ama model gereksiz `[nokta][nokta]` token çiftlerini öğrenir.

**Hatalı Kod:**
```python
text = f"{title}. {abstract}" if abstract else title
# title="Seçim sonuçları açıklandı."  →  "Seçim sonuçları açıklandı.. Abstract"
```

**Düzeltme:**
```python
title_clean    = title.rstrip(' .') + '.' if title else ''
abstract_clean = abstract.strip()
text = f"{title_clean} {abstract_clean}".strip() if abstract_clean else title_clean
```

---

## 5. 🟢 DÜŞÜK Seviye Kusurlar (B-20)

---

### B-20 — Confusion matrix hücre rengi global max'a göre — bazı hücreler okunamaz
**Cell:** Cell 25 | **Kategori:** Görselleştirme

**Sorun:** Metin rengi belirleme kodu `cm[i,j] > cm.max() / 2` kullanıyor. Diyagonal değer (doğru tahminler) çok büyükse `cm.max() / 2` yüksek bir eşik olur ve düşük değerli hücreler de beyaz metin alır. Açık mavi arka plan üzerinde beyaz metin okunmaz.

**Hatalı Kod:**
```python
color = "white" if cm[i, j] > cm.max() / 2 else "black"
# cm.max()=120000 ise eşik=60000
# cm[i,j]=100 olan hücre bile beyaz metin alabilir
```

**Düzeltme:**
```python
# Hücre bazında normalize et:
cm_norm = cm / cm.max(axis=1, keepdims=True).clip(min=1)
color = "white" if cm_norm[i, j] > 0.5 else "black"
```

---

## 6. Düzeltme Öncelik Sırası

| Adım | Bug ID | Eylem |
|---|---|---|
| 1 (Hemen) | B-02 | **Kernel → Restart & Run All** — tüm stale değerleri temizle |
| 2 (Hemen) | B-01 | `NewsDataset`'i önceden tokenize edecek şekilde yeniden yaz |
| 3 (Bugün) | B-07 | NaN handler'da `optimizer.zero_grad()` satırını sil |
| 4 (Bugün) | B-03 | Sanity check'e `scaler.scale(loss).backward()` akışı ekle |
| 5 (Bu hafta) | B-05 / B-06 | Resume mekanizmasını training loop'a entegre et + `best_f1` sync |
| 6 (Bu hafta) | B-04 | `global_step += 1` ekle |
| 7 (Bu hafta) | B-08 | `dir()` → `globals()` düzeltmesi |
| 8 (Bu hafta) | B-09 | `evaluate()` içine `autocast` ekle |
| 9 (Bu hafta) | B-10 | `scaler.state_dict()` checkpoint'e ekle |
| 10 (Bu hafta) | B-11 | `torch.load` `weights_only` parametresi ekle |
| 11 (Bu hafta) | B-12 | `pin_memory` koşulunu `num_workers > 0` ile sınırla |
| 12 (Bu hafta) | B-13 | `best_f1` tek kaynakta birleştir |
| 13 (Bu hafta) | B-14 | Test metni indeks hesabını batch gerçek boyutuna göre yap |
| 14 (İsteğe bağlı) | B-15 – B-19 | Orta seviye iyileştirmeler |
| 15 (İsteğe bağlı) | B-20 | Confusion matrix renk düzeltmesi |

---

*Rapor sonu — 20 kusur tespit edilmiştir.*
