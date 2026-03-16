"""
Türkçe Haber Sınıflandırma — DistilBERT Fine-Tuning
====================================================
Veri: batubayk/TR-News
Model: dbmdz/distilbert-base-turkish-cased
"""

import csv
import json
import math
import time
import random
import contextlib
import numpy as np
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import classification_report, accuracy_score, f1_score

# ─── Ayarlar ───────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_NAME = "dbmdz/distilbert-base-turkish-cased"
MAX_LEN = 256
BATCH_SIZE = 32
GRAD_ACCUM = 2          # Efektif batch = 64
EPOCHS = 4
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
LABEL_SMOOTH = 0.05
MAX_GRAD_NORM = 1.0
SEED = 42

csv.field_size_limit(10**7)

# ─── Kategori eşleme: 122 ham etiketi 10 ana kategoriye indir ───
CATEGORY_MAP = {
    # Türkiye / Gündem / Siyaset
    "Türkiye": "Gündem", "turkiye": "Gündem", "Gündem": "Gündem",
    "siyaset": "Gündem", "Polemik": "Gündem",
    "2019 Yerel Seçim": "Gündem", "23 Haziran seçimleri": "Gündem",
    "secim_2015": "Gündem", "secim": "Gündem", "Seçim": "Gündem",
    "Seçim 2015": "Gündem", "yerel_yonetimler": "Gündem",
    "H. Bunu Konuşuyor": "Gündem", "15 Temmuz davaları": "Gündem",
    "Haberin Var Mı?": "Gündem", "Kadına Şiddet": "Gündem",
    "sokak": "Gündem", "Ortak Gelecek": "Gündem",
    "Savunma Sanayi": "Gündem",

    # Dünya
    "Dünya": "Dünya", "dunya": "Dünya", "Dünyadan": "Dünya",
    "BBC": "Dünya", "english": "Dünya",

    # Spor
    "Spor": "Spor", "spor": "Spor",
    "futbol": "Spor", "Futbol": "Spor",
    "basketbol": "Spor", "Basketbol": "Spor",
    "Voleybol": "Spor", "Tenis": "Spor", "Hentbol": "Spor",
    "Motor Sporları": "Spor", "Olimpiyat": "Spor",
    "diger_sporlar": "Spor", "İddaa": "Spor",
    "EURO 2016": "Spor", "2016 Avrupa Şampiyonası": "Spor",
    "2018 Dünya Kupası": "Spor", "Dünya Kupası 2018": "Spor",
    "2016 Rio Olimpiyatları": "Spor", "foto_spor": "Spor",
    "2018 DK Tarihçe": "Spor",

    # Ekonomi
    "Ekonomi": "Ekonomi", "ekonomi": "Ekonomi",
    "Makro Ekonomi": "Ekonomi", "Para": "Ekonomi",
    "Emlak": "Ekonomi", "Enerji": "Ekonomi",
    "Döviz": "Ekonomi", "Borsa": "Ekonomi", "Altın": "Ekonomi",
    "Sigorta": "Ekonomi", "Sosyal Güvenlik": "Ekonomi",
    "Bitcoin": "Ekonomi", "Girişimcilik": "Ekonomi",
    "Akdeniz Ekonomi Forumu": "Ekonomi",
    "Ege Ekonomik Forum 2017": "Ekonomi",

    # Teknoloji & Bilim
    "Teknoloji": "Teknoloji", "bilim_ve_teknoloji": "Teknoloji",
    "uzay": "Teknoloji",

    # Sağlık
    "Sağlık": "Sağlık", "saglik": "Sağlık",

    # Kültür & Sanat & Magazin
    "Sanat": "Kültür-Sanat", "Kültür-Sanat": "Kültür-Sanat",
    "kultur-sanat": "Kültür-Sanat", "foto_kultur_sanat": "Kültür-Sanat",
    "Müzik": "Kültür-Sanat", "konser": "Kültür-Sanat",
    "Televizyon": "Kültür-Sanat", "sinema": "Kültür-Sanat",
    "kitap": "Kültür-Sanat", "Biyografi": "Kültür-Sanat",
    "Fiskos": "Kültür-Sanat", "Magazin": "Kültür-Sanat",
    "Cemiyet Hayatı": "Kültür-Sanat", "Medya": "Kültür-Sanat",
    "Röportajlar": "Kültür-Sanat", "Özel Röportajlar": "Kültür-Sanat",
    "Özel": "Kültür-Sanat", "etkinlik": "Kültür-Sanat",

    # Eğitim
    "Eğitim": "Eğitim", "egitim": "Eğitim",

    # Yaşam
    "Yaşam": "Yaşam", "yasam": "Yaşam", "İş-Yaşam": "Yaşam",
    "calisma_yasami": "Yaşam", "Seyahat": "Yaşam", "gezi": "Yaşam",
    "Turizm": "Yaşam", "cevre": "Yaşam",
    "surdurulebilir_yasam": "Yaşam", "Ramazan": "Yaşam",
    "Tarifler": "Yaşam", "Yemek Yapma": "Yaşam",
    "Nasıl Yapılır": "Yaşam", "Alışveriş": "Yaşam",
    "Güvenli Alışveriş": "Yaşam", "Moda": "Yaşam", "moda": "Yaşam",
    "Evde Ek İş": "Yaşam", "Sıfır Atık": "Yaşam",
    "Merak Edilenler": "Yaşam", "Nedir": "Yaşam",
    "Astroloji": "Yaşam", "astroloji": "Yaşam",
    "Şipşak": "Yaşam", "Takılın": "Yaşam",
    "MOTY 2019": "Yaşam",

    # Otomobil
    "Otomobil": "Otomobil", "otomobil": "Otomobil",
}

# Kategorilere dönüşmeyen, çok küçük veya boş olanlar atlanır
SKIP_TOPICS = {"", "diger", "Diğer", "General", "Yazı Dizisi",
               "yazi_dizileri", "pazar_yazilari",
               "cumhuriyet_ege", "cumhuriyet_pazar", "AIRPORT"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── Veri yükleme ──────────────────────────────────────────
def load_csv(path):
    rows = []
    skipped_skip = 0
    skipped_unmapped = 0
    skipped_short = 0
    unmapped_topics = Counter()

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
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            text = f"{title}. {abstract}" if abstract else title
            if len(text) < 10:
                skipped_short += 1
                continue
            rows.append({"text": text, "category": category})

    total_read = len(rows) + skipped_skip + skipped_unmapped + skipped_short
    print(f"  {path.name}: {len(rows):,} / {total_read:,}")
    if skipped_skip:
        print(f"    Atlanan (SKIP_TOPICS): {skipped_skip:,}")
    if skipped_unmapped:
        print(f"    Atlanan (eşleme dışı): {skipped_unmapped:,}")
        for topic, count in unmapped_topics.most_common(5):
            print(f"      '{topic}': {count:,}")
    if skipped_short:
        print(f"    Atlanan (kısa metin): {skipped_short:,}")
    return rows


class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        print(f"  Tokenizing {len(texts):,} metin...", flush=True)
        enc = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
        )
        self.input_ids = np.array(enc["input_ids"], dtype=np.int32)
        self.attention_mask = np.array(enc["attention_mask"], dtype=np.int32)
        self.labels = np.array(labels, dtype=np.int64)
        print(f"  Tokenizasyon tamamlandı. Shape: {self.input_ids.shape}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.from_numpy(self.input_ids[idx].astype(np.int64)),
            "attention_mask": torch.from_numpy(self.attention_mask[idx].astype(np.int64)),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class EarlyStopping:
    def __init__(self, patience=2, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        if score < self.best_score + self.min_delta:
            self.counter += 1
            return self.counter >= self.patience
        self.best_score = score
        self.counter = 0
        return False


def evaluate(model, dataloader, device):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    return np.array(preds_all), np.array(labels_all)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1) Veri yükle
    print("\n[1/6] Veri yükleniyor...")
    train_rows = load_csv(DATA_DIR / "train.csv")
    val_rows = load_csv(DATA_DIR / "validation.csv")
    test_rows = load_csv(DATA_DIR / "test.csv")
    print(f"  Train: {len(train_rows):,}  Val: {len(val_rows):,}  Test: {len(test_rows):,}")

    # Kategori -> id
    categories = sorted(set(r["category"] for r in train_rows))
    cat2id = {c: i for i, c in enumerate(categories)}
    id2cat = {i: c for c, i in cat2id.items()}
    num_labels = len(categories)
    print(f"  Kategoriler ({num_labels}): {categories}")

    # Label mapping kaydet
    label_map = {"cat2id": cat2id, "id2cat": {str(k): v for k, v in id2cat.items()}}
    with open(MODEL_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    # Dağılım
    dist = Counter(r["category"] for r in train_rows)
    for c in categories:
        print(f"    {c}: {dist[c]:,}")

    # 2) Tokenizer
    print("\n[2/6] Tokenizer yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 3) Datasets
    print("[3/6] Dataset'ler hazırlanıyor...")
    train_texts = [r["text"] for r in train_rows]
    train_labels = [cat2id[r["category"]] for r in train_rows]
    val_texts = [r["text"] for r in val_rows]
    val_labels = [cat2id[r["category"]] for r in val_rows]
    test_texts = [r["text"] for r in test_rows]
    test_labels = [cat2id[r["category"]] for r in test_rows]

    train_ds = NewsDataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_ds = NewsDataset(val_texts, val_labels, tokenizer, MAX_LEN)
    test_ds = NewsDataset(test_texts, test_labels, tokenizer, MAX_LEN)

    # WeightedRandomSampler — sınıf dengesizliğini örnekleme düzeyinde çöz
    train_dist = Counter(train_labels)
    class_counts = np.array([train_dist[i] for i in range(num_labels)])
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * num_labels

    sample_weights = np.array([class_weights[label] for label in train_labels])
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(train_ds),
        replacement=True,
    )

    print("  Sınıf ağırlıkları:")
    for i in range(num_labels):
        print(f"    [{i}] {categories[i]:<16} weight={class_weights[i]:.4f}  samples={class_counts[i]:,}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, num_workers=0, pin_memory=pin)

    # 4) Model
    print("\n[4/6] Model yükleniyor...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2cat,
        label2id=cat2id,
    )
    model.to(device)

    # 5) Eğitim
    print("\n[5/6] Eğitim başlıyor...")
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"  Total steps: {total_steps:,}  Warmup: {warmup_steps:,}")

    use_amp = device.type == "cuda"
    scaler = GradScaler(device.type) if use_amp else None

    early_stop = EarlyStopping(patience=2, min_delta=0.001)
    best_f1 = 0.0
    history = {"train_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=True)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            ctx = autocast(device.type, dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with ctx:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels) / GRAD_ACCUM

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * GRAD_ACCUM

            is_accum_step = (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_loader)
            if is_accum_step:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            pbar.set_postfix(loss=f"{total_loss/(step+1):.4f}")

        avg_loss = total_loss / len(train_loader)
        history["train_loss"].append(avg_loss)

        # Validation
        preds, labels_arr = evaluate(model, val_loader, device)
        acc = accuracy_score(labels_arr, preds)
        f1 = f1_score(labels_arr, preds, average="macro")
        history["val_acc"].append(acc)
        history["val_f1"].append(f1)
        print(f"  Epoch {epoch+1} Val — Acc: {acc:.4f} | F1-macro: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"  En iyi model kaydedildi (F1: {f1:.4f})")

        if early_stop(f1):
            print(f"  Early stopping (patience={early_stop.patience})")
            break

    # 6) Test
    print("\n[6/6] Test sonuçları...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    preds, labels_arr = evaluate(model, test_loader, device)
    target_names = [id2cat[i] for i in range(num_labels)]
    print(classification_report(labels_arr, preds, target_names=target_names, digits=4))

    test_acc = accuracy_score(labels_arr, preds)
    test_f1 = f1_score(labels_arr, preds, average="macro")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1-macro: {test_f1:.4f}")
    print(f"\nModel kaydedildi: {MODEL_DIR}")

    # training_info.json kaydet
    training_info = {
        "model_name": MODEL_NAME,
        "num_labels": num_labels,
        "categories": categories,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "effective_batch": BATCH_SIZE * GRAD_ACCUM,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "warmup_ratio": WARMUP_RATIO,
        "label_smoothing": LABEL_SMOOTH,
        "use_amp": use_amp,
        "best_val_f1": best_f1,
        "test_accuracy": test_acc,
        "test_f1_macro": test_f1,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "history": history,
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(MODEL_DIR / "training_info.json", "w", encoding="utf-8") as f:
        json.dump(training_info, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
