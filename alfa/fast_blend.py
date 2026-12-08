"""
Hızlı blend + threshold + stacking — kaydedilmiş OOF/test arrays üzerinde.
Ana pipeline saatlerdir blend search'te kalırsa, bu script saniyeler içinde
optimal sonucu üretir. Sklearn balanced_accuracy_score yerine numpy custom impl.
"""
import os, time, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DIR = r"c:/Users/LENOVO/Desktop/Aktif Projeler/alfa/"
t0 = time.time()
def log(m): print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)

# Numpy-only balanced accuracy (sklearn'den ~50x hızlı)
def fast_ba(y_true, y_pred, n_classes):
    # Per-class recall = TP / (TP + FN); BA = mean(recall)
    recalls = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = y_true == c
        if mask.sum() == 0: recalls[c] = 0
        else: recalls[c] = (y_pred[mask] == c).mean()
    return recalls.mean()

log("Loading OOFs...")
try:
    oof_lgb = np.load(DIR + "oof_lgb.npy")
    oof_xgb = np.load(DIR + "oof_xgb.npy")
    oof_fh  = np.load(DIR + "oof_fh.npy")
    test_lgb = np.load(DIR + "test_lgb.npy")
    test_xgb = np.load(DIR + "test_xgb.npy")
    test_fh  = np.load(DIR + "test_fh.npy")
    log(f"OOF shapes: lgb {oof_lgb.shape} xgb {oof_xgb.shape} fh {oof_fh.shape}")
except FileNotFoundError as e:
    print(f"OOF arrays not yet saved: {e}")
    raise SystemExit(1)

train = pd.read_csv(DIR + "train.csv")
test  = pd.read_csv(DIR + "test.csv")
le = LabelEncoder()
y = le.fit_transform(train['Irrigation_Need'])
high_idx = le.transform(['High'])[0]
n_classes = len(le.classes_)
log(f"y shape {y.shape}, high_idx={high_idx}")

# Per-model BA
log(f"LGB OOF BA: {fast_ba(y, np.argmax(oof_lgb, axis=1), n_classes):.5f}")
log(f"XGB OOF BA: {fast_ba(y, np.argmax(oof_xgb, axis=1), n_classes):.5f}")
log(f"FH  OOF BA: {fast_ba(y, np.argmax(oof_fh, axis=1), n_classes):.5f}")

# 3-way blend search — fine grid, fast
log("Fast blend search (50x50 grid x 80 thresholds)...")
ts = time.time()
best = (0, None, None, None, None)
grids = np.linspace(0, 1, 51)  # 0.02 step
thrs  = np.arange(0.05, 0.55, 0.01)
for w0 in grids:
    for w1 in grids:
        w2 = 1 - w0 - w1
        if w2 < -1e-9 or w2 > 1+1e-9: continue
        w2 = max(0, min(1, w2))
        blend = w0*oof_lgb + w1*oof_xgb + w2*oof_fh
        argmax_pred = np.argmax(blend, axis=1)
        high_proba = blend[:, high_idx]
        for thr in thrs:
            p = argmax_pred.copy()
            p[high_proba > thr] = high_idx
            s = fast_ba(y, p, n_classes)
            if s > best[0]: best = (s, w0, w1, w2, thr)
elapsed = time.time()-ts
best_score, w_lgb, w_xgb, w_fh, thr = best
log(f"Search done in {elapsed:.1f}s")
log(f"Best blend: lgb={w_lgb:.3f} xgb={w_xgb:.3f} fh={w_fh:.3f} thr={thr:.3f} | OOF BA={best_score:.5f}")

# Test predictions
test_blend = w_lgb*test_lgb + w_xgb*test_xgb + w_fh*test_fh
test_pred = np.argmax(test_blend, axis=1)
test_pred[test_blend[:, high_idx] > thr] = high_idx

sub = pd.DataFrame({'id': test['id'], 'Irrigation_Need': le.inverse_transform(test_pred)})
sub_path = DIR + "submission_fast.csv"
sub.to_csv(sub_path, index=False)
log(f"Saved: {sub_path}")
print(sub['Irrigation_Need'].value_counts())

with open(DIR + "fast_blend_meta.json","w") as f:
    json.dump({
        'oof_balanced_accuracy': float(best_score),
        'w_lgb': float(w_lgb), 'w_xgb': float(w_xgb), 'w_fh': float(w_fh),
        'high_threshold': float(thr),
    }, f, indent=2)
log(f"Total: {time.time()-t0:.1f}s")
