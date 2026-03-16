# ════════════════════════════════════════════════════════════════════
# HÜCRE 1 — settings  (id: "settings")
# Değişiklikler:
#   • CLEAN_RUN bayrağı + dizin temizliği (Hata 1)
#   • EPOCHS 4 → 8  (Hata 8)
# ════════════════════════════════════════════════════════════════════

import shutil

# ── Dizin ayarları ────────────────────────────────────────────────────
if IS_COLAB:
    BASE_DIR = Path("/content/news_project")
    BASE_DIR.mkdir(exist_ok=True)
else:
    BASE_DIR = Path(r"C:\Users\LENOVO\Desktop\Aktif Projeler\news")

DATA_DIR  = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
BEST_DIR  = MODEL_DIR / "best"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── Temiz çalıştırma kontrolü ─────────────────────────────────────────
# True  → önceki model/checkpoint dosyaları silinir, sıfırdan eğitim
# False → mevcut checkpoint'ten devam edilir (resume)
CLEAN_RUN = True

if CLEAN_RUN:
    for d in [BEST_DIR, MODEL_DIR]:
        if d.exists():
            shutil.rmtree(d)
            print(f"✓ Temizlendi: {d}")
    print("✓ Temiz çalıştırma — eski artefaktlar silindi")
else:
    print("↩️  Devam modu — mevcut checkpoint'ler korunuyor")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
BEST_DIR.mkdir(parents=True, exist_ok=True)

# ── Colab'da veri setini HuggingFace'ten indir ────────────────────────
if IS_COLAB and not (DATA_DIR / "train.csv").exists():
    from datasets import load_dataset
    print("📥 TR-News veri seti indiriliyor...")
    ds = load_dataset("batubayk/TR-News")
    for split in ["train", "validation", "test"]:
        ds[split].to_pandas().to_csv(DATA_DIR / f"{split}.csv", index=False)
        print(f"  ✓ {split}.csv ({len(ds[split]):,} satır)")

# ── Device ────────────────────────────────────────────────────────────
cuda_available = torch.cuda.is_available()
device = torch.device("cuda:0") if cuda_available else torch.device("cpu")

if cuda_available:
    torch.cuda.empty_cache()
    torch.backends.cudnn.enabled   = True
    torch.backends.cudnn.benchmark = True

# ── Hiperparametreler ─────────────────────────────────────────────────
MODEL_NAME    = "dbmdz/distilbert-base-turkish-cased"
MAX_LEN       = 256
BATCH_SIZE    = 32 if cuda_available else 8
EPOCHS        = 8           # 4 → 8: early stopping ile korunur, erken durabilir
LR            = 2e-5
WEIGHT_DECAY  = 0.01
WARMUP_RATIO  = 0.06
MAX_GRAD_NORM = 1.0
GRAD_ACCUM    = 2
LABEL_SMOOTH  = 0.05
USE_AMP       = cuda_available
SEED          = 42

NUM_WORKERS = 0 if IS_WINDOWS else (4 if cuda_available else 0)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)
csv.field_size_limit(10**7)

print("=" * 70)
print("🖥️  SİSTEM BİLGİSİ")
print("=" * 70)
print(f"Device       : {device}")
if cuda_available:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU          : {props.name}")
    print(f"VRAM         : {props.total_memory / 1024**3:.1f} GB")
print(f"Mixed Prec.  : {USE_AMP}")
print(f"num_workers  : {NUM_WORKERS}")
print()
print(f"Model        : {MODEL_NAME}")
print(f"Batch Size   : {BATCH_SIZE}  (Grad Accum: {GRAD_ACCUM} → Efektif: {BATCH_SIZE * GRAD_ACCUM})")
print(f"Max Len      : {MAX_LEN}")
print(f"Epochs       : {EPOCHS}  (early stopping patience=3 ile korunur)")
print(f"LR           : {LR}")
print(f"Label Smooth : {LABEL_SMOOTH}")
print(f"Clean Run    : {CLEAN_RUN}")
print("=" * 70)


# ════════════════════════════════════════════════════════════════════
# HÜCRE 2 — dataset  (id: "dataset")
# Değişiklikler:
#   • Tokenizasyon __init__'e taşındı, __getitem__ sadece tensor dönüyor
#     (Hata 2 — en kritik performans düzeltmesi)
# ════════════════════════════════════════════════════════════════════

class NewsDataset(Dataset):
    """
    Tüm metinler __init__'de bir kez tokenize edilir.
    __getitem__ yalnızca önceden hesaplanmış tensörleri döner.
    WeightedRandomSampler + replacement=True senaryosunda
    aynı index birden fazla örneklenebilir; bu yapıda her
    erişim O(1) sözlük okumaya indirgenir.
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_len: int,
        desc: str = "dataset",
    ):
        print(f"  [{desc}] {len(texts):,} metin tokenize ediliyor...", flush=True)
        # Tüm veriyi tek seferde tokenize et
        encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            # return_tensors="pt" kullanmıyoruz:
            # batch tokenizasyonda liste döner, __getitem__'da tensor'a çevrilir
        )
        # Python listelerini NumPy'ye çevir → tensor dönüşümü daha hızlı
        self.input_ids      = np.array(encodings["input_ids"],      dtype=np.int32)
        self.attention_mask = np.array(encodings["attention_mask"], dtype=np.int32)
        self.labels         = np.array(labels,                      dtype=np.int64)
        print(f"  [{desc}] ✓ Tokenizasyon tamamlandı  "
              f"(input_ids shape: {self.input_ids.shape})")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        return {
            "input_ids":      torch.tensor(self.input_ids[idx],      dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels":         torch.tensor(self.labels[idx],         dtype=torch.long),
        }


print("Tokenizer yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_texts  = [r["text"]              for r in train_rows]
train_labels = [cat2id[r["category"]]  for r in train_rows]
val_texts    = [r["text"]              for r in val_rows]
val_labels   = [cat2id[r["category"]]  for r in val_rows]
test_texts   = [r["text"]              for r in test_rows]
test_labels  = [cat2id[r["category"]]  for r in test_rows]

train_ds = NewsDataset(train_texts, train_labels, tokenizer, MAX_LEN, desc="train")
val_ds   = NewsDataset(val_texts,   val_labels,   tokenizer, MAX_LEN, desc="val")
test_ds  = NewsDataset(test_texts,  test_labels,  tokenizer, MAX_LEN, desc="test")

# ── WeightedRandomSampler ─────────────────────────────────────────────
class_counts  = np.array([train_dist[id2cat[i]] for i in range(num_labels)])
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * num_labels
sample_weights = np.array([class_weights[label] for label in train_labels])
sampler = WeightedRandomSampler(
    weights=torch.from_numpy(sample_weights).float(),
    num_samples=len(train_ds),
    replacement=True,
)

# ── DataLoader ────────────────────────────────────────────────────────
train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=cuda_available,
    persistent_workers=(NUM_WORKERS > 0),
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE * 2,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=cuda_available,
    persistent_workers=(NUM_WORKERS > 0),
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE * 2,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=cuda_available,
    persistent_workers=(NUM_WORKERS > 0),
)

print(f"\n✓ Train batches : {len(train_loader):,}")
print(f"✓ Val batches   : {len(val_loader):,}")
print(f"✓ Test batches  : {len(test_loader):,}")
print(f"✓ num_workers   : {NUM_WORKERS}")
print(f"✓ pin_memory    : {cuda_available}")
print(f"\nSınıf ağırlıkları:")
for i, c in id2cat.items():
    print(f"  [{i}] {c:<16} weight={class_weights[i]:.4f}  samples={class_counts[i]:,}")


# ════════════════════════════════════════════════════════════════════
# HÜCRE 3 — callbacks  (id: "callbacks")
# Değişiklikler:
#   • total_steps: floor → math.ceil  (Hata 6)
#   • torch.load: weights_only=False eklendi  (Hata 3)
#   • TrainingState.best_f1 kaldırıldı, tek kaynak checkpoint.best_f1  (Hata 7)
# ════════════════════════════════════════════════════════════════════

import math

# ── Label Smoothing Cross Entropy Loss ───────────────────────────────
class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with label smoothing for regularization."""
    def __init__(self, smoothing: float = 0.0):
        super().__init__()
        self.smoothing  = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs  = torch.log_softmax(logits, dim=-1)
        nll_loss   = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


@dataclass
class TrainingState:
    epoch:          int   = 0
    global_step:    int   = 0
    # best_f1 KALDIRILDI — tek kaynak: checkpoint.best_f1
    failed_batches: int   = 0
    history: Dict = field(default_factory=lambda: {
        "train_loss": [], "val_loss": [], "val_acc": [],
        "val_f1": [], "val_precision": [], "val_recall": [],
    })


class EarlyStopping:
    def __init__(self, patience: int = 3, min_delta: float = 1e-3):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = 0.0

    def __call__(self, f1: float) -> bool:
        if f1 > self.best + self.min_delta:
            self.best    = f1
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class FullCheckpoint:
    """Full checkpoint with model, optimizer, scheduler and training state."""

    def __init__(self, best_dir: Path, checkpoint_dir: Path):
        self.best_dir       = Path(best_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.best_f1        = 0.0           # tek best_f1 kaynağı
        self.best_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_epoch(
        self, epoch: int, model, tokenizer, optimizer, scheduler,
        train_state: TrainingState, metrics: Dict,
    ):
        """Save full checkpoint at end of epoch for resume capability."""
        epoch_dir = self.checkpoint_dir / f"checkpoint-epoch-{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(epoch_dir))
        tokenizer.save_pretrained(str(epoch_dir))

        # JSON-serializable training state ayrı kaydediliyor
        training_state_meta = {
            "epoch":       epoch,
            "global_step": train_state.global_step,
            "best_f1":     self.best_f1,       # checkpoint'in kendi best_f1'i
            "history":     train_state.history,
            "metrics":     metrics,
        }
        with open(epoch_dir / "training_state.json", "w", encoding="utf-8") as f:
            json.dump(training_state_meta, f, indent=2, ensure_ascii=False)

        # Optimizer ve scheduler ayrı .pt dosyasına (weights_only=False gerektirir)
        torch.save(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            epoch_dir / "optimizer_state.pt",
        )
        logger.info(f"Checkpoint saved: {epoch_dir}")

    def maybe_save_best(
        self, model, tokenizer, metrics: Dict, info: Dict,
    ) -> bool:
        """Save best model if F1 improved."""
        f1 = metrics.get("val_f1", 0.0)
        if f1 <= self.best_f1:
            return False
        try:
            self.best_f1 = f1
            model.save_pretrained(str(self.best_dir))
            tokenizer.save_pretrained(str(self.best_dir))
            meta = {
                "metrics":   metrics,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                **info,
            }
            with open(self.best_dir / "checkpoint_info.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            logger.error(f"Checkpoint hatası: {e}")
            return False

    @staticmethod
    def resume(
        checkpoint_path: Path, model, optimizer, scheduler,
    ) -> Tuple[int, Dict]:
        """Resume training from checkpoint."""
        json_path = checkpoint_path / "training_state.json"
        opt_path  = checkpoint_path / "optimizer_state.pt"

        if not json_path.exists():
            raise FileNotFoundError(f"Training state bulunamadı: {json_path}")
        if not opt_path.exists():
            raise FileNotFoundError(f"Optimizer state bulunamadı: {opt_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            state = json.load(f)

        # weights_only=False: optimizer/scheduler dict içerdiği için gerekli
        opt_state = torch.load(opt_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(opt_state["optimizer_state_dict"])
        scheduler.load_state_dict(opt_state["scheduler_state_dict"])

        logger.info(
            f"Resumed from epoch {state['epoch']}, best_f1={state['best_f1']:.4f}"
        )
        return state["epoch"], state["history"], state["best_f1"]


# ── Loss, Optimizer, Scheduler ───────────────────────────────────────
criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTH)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR, weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999), eps=1e-8,
)

# math.ceil: son batch GRAD_ACCUM'a tam bölünmese de optimizer adımı atılır
total_steps  = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)
scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

scaler = GradScaler("cuda") if USE_AMP else None

# ── Callback'ler ─────────────────────────────────────────────────────
early_stop  = EarlyStopping(patience=3, min_delta=1e-3)
checkpoint  = FullCheckpoint(BEST_DIR, MODEL_DIR)
train_state = TrainingState()

print(f"Toplam adım    : {total_steps:,}  (math.ceil kullanıldı)")
print(f"Warmup adımı   : {warmup_steps:,} ({WARMUP_RATIO*100:.0f}%)")
print(f"Label Smooth   : {LABEL_SMOOTH}")
print(f"Mixed Prec.    : {USE_AMP}")
print(f"Grad Accum     : {GRAD_ACCUM}")
print("✓ Hazır")


# ════════════════════════════════════════════════════════════════════
# HÜCRE 4 — training-loop  (id: "training-loop")
# Değişiklikler:
#   • CLEAN_RUN=False ise checkpoint'ten resume edilir  (Hata 4)
#   • train_state.best_f1 ataması kaldırıldı  (Hata 7)
#   • resume() dönüş imzası güncellendi (best_f1 de alınıyor)
# ════════════════════════════════════════════════════════════════════

# ── run_epoch ve evaluate fonksiyonları değişmedi, olduğu gibi kalır ──
# (Notebook'taki mevcut implementasyonları kullan)


# ── Resume kontrolü ───────────────────────────────────────────────────
start_epoch = 1

if not CLEAN_RUN:
    existing_ckpts = sorted(
        [
            d for d in MODEL_DIR.iterdir()
            if d.is_dir()
            and d.name.startswith("checkpoint-epoch-")
            and (d / "training_state.json").exists()
            and (d / "optimizer_state.pt").exists()
        ],
        key=lambda d: int(d.name.split("-")[-1]),
        reverse=True,
    )
    if existing_ckpts:
        latest = existing_ckpts[0]
        print(f"↩️  Checkpoint bulundu: {latest.name} — devam ediliyor...")
        start_epoch, history, best_f1_resumed = FullCheckpoint.resume(
            latest, model, optimizer, scheduler
        )
        start_epoch          += 1
        train_state.history   = history
        checkpoint.best_f1    = best_f1_resumed   # tek kaynak güncellendi
        print(f"   Epoch {start_epoch}'dan başlanıyor | best_f1={checkpoint.best_f1:.4f}")
    else:
        print("ℹ️  Checkpoint bulunamadı — epoch 1'den başlanıyor")
else:
    history = train_state.history


# ════════════════════════════════════════════════════════════════════
# ANA EĞİTİM DÖNGÜSÜ
# ════════════════════════════════════════════════════════════════════

history = train_state.history

logger.info("🚀 Eğitim başlıyor...")
logger.info(f"  Device: {device} | AMP: {USE_AMP} | Batch: {BATCH_SIZE} × Accum {GRAD_ACCUM}")

t_start = time.time()

try:
    for epoch in range(start_epoch, EPOCHS + 1):
        print(f"\n{'═'*65}")
        print(f"EPOCH {epoch}/{EPOCHS}")
        print(f"{'═'*65}")

        train_loss, failed = run_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion,
            device, GRAD_ACCUM, epoch, EPOCHS,
        )
        train_state.failed_batches += failed

        print(f"  → Val tahminleri hesaplanıyor...", flush=True)
        val_metrics = evaluate(model, val_loader, criterion, device)

        train_state.epoch = epoch
        # best_f1 artık sadece checkpoint nesnesinde tutulur (Hata 7 düzeltmesi)

        for k in history:
            v = train_loss if k == "train_loss" else val_metrics.get(k, 0.0)
            history[k].append(v)

        elapsed = time.time() - t_start
        print(f"\n  📊 Sonuçlar:")
        print(f"     Train Loss : {train_loss:.4f}")
        print(f"     Val Loss   : {val_metrics['val_loss']:.4f}")
        print(f"     Val Acc    : {val_metrics['val_acc']:.4f}")
        print(f"     Val F1     : {val_metrics['val_f1']:.4f}  ⭐")
        print(f"     Süre       : {int(elapsed//60)}m{int(elapsed%60):02d}s")
        if failed > 0:
            print(f"     ⚠️  Failed  : {failed} batch")

        checkpoint.save_epoch(
            epoch, model, tokenizer, optimizer, scheduler,
            train_state, val_metrics,
        )

        saved = checkpoint.maybe_save_best(
            model, tokenizer, val_metrics, {"epoch": epoch}
        )
        if saved:
            print(f"     ✅ En iyi model kaydedildi! F1={checkpoint.best_f1:.4f}")

        if cuda_available:
            used  = torch.cuda.memory_allocated(0) / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"     🎮 VRAM     : {used:.2f} / {total:.1f} GB")

        if early_stop(val_metrics["val_f1"]):
            print(f"\n  ⛔ Early stopping tetiklendi (patience={early_stop.patience})")
            break

    total_time = time.time() - t_start
    print(f"\n{'═'*65}")
    print(f"✅ EĞİTİM TAMAMLANDI")
    print(f"   Toplam Süre   : {int(total_time//60)}m{int(total_time%60):02d}s")
    print(f"   En İyi F1     : {checkpoint.best_f1:.4f}")
    print(f"   Best Model    : {BEST_DIR}")
    print(f"{'═'*65}")

except KeyboardInterrupt:
    elapsed = time.time() - t_start
    print(f"\n⚠️  Eğitim durduruldu ({int(elapsed//60)}m{int(elapsed%60):02d}s)")
    print(f"   Son checkpoint: checkpoint-epoch-{train_state.epoch}")
    print(f"   Devam için CLEAN_RUN=False yapıp hücreyi yeniden çalıştırın.")

except Exception as e:
    logger.error(f"❌ Kritik hata: {e}", exc_info=True)
    raise