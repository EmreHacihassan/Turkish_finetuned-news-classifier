"""
Stacking meta-learner — kagglefinal.py'nin ürettiği OOF arrays üzerinde 2. katman.

Kullanım: kagglefinal.py çalıştıktan sonra bu script:
  • oof_lgb / oof_xgb / oof_fh  +  raw feature subset üzerinde meta LGB eğitir
  • OOF BA'yı raporlar
  • test üzerinde tahmin yapar, eğer iyi ise submission_stacked.csv yazar
"""
import os, json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

DIR = r"c:/Users/LENOVO/Desktop/Aktif Projeler/alfa/"
SEED = 42
N_FOLDS = 5
t0 = time.time()
def log(msg): print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

log("Loading OOF arrays + raw data...")
oof_lgb = np.load(DIR + "oof_lgb.npy")
oof_xgb = np.load(DIR + "oof_xgb.npy")
oof_fh  = np.load(DIR + "oof_fh.npy")
test_lgb = np.load(DIR + "test_lgb.npy")
test_xgb = np.load(DIR + "test_xgb.npy")
test_fh  = np.load(DIR + "test_fh.npy")

train = pd.read_csv(DIR + "train.csv")
test  = pd.read_csv(DIR + "test.csv")
y_raw = train['Irrigation_Need']
le = LabelEncoder(); y = le.fit_transform(y_raw)
high_idx = le.transform(['High'])[0]
n_classes = len(le.classes_)
log(f"OOFs loaded — y shape {y.shape}, classes {list(le.classes_)}")

# Raw features that we want as additional meta-features
# (en güçlü EDA driver'lar)
raw_features = ['Soil_Moisture','Temperature_C','Wind_Speed_kmh','Rainfall_mm',
                'Sunlight_Hours','Humidity','Soil_pH','Organic_Carbon',
                'Previous_Irrigation_mm']
X_raw = train[raw_features].values.astype(np.float32)
X_raw_test = test[raw_features].values.astype(np.float32)

# Stack meta features: 9 OOF probas + 9 raw = 18 features
meta_train = np.hstack([oof_lgb, oof_xgb, oof_fh, X_raw]).astype(np.float32)
meta_test  = np.hstack([test_lgb, test_xgb, test_fh, X_raw_test]).astype(np.float32)
log(f"Meta features: train {meta_train.shape}, test {meta_test.shape}")

# Sample weights
from sklearn.utils.class_weight import compute_class_weight
cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
cw_dict = dict(zip(np.unique(y).tolist(), cw.tolist()))
cw_dict[high_idx] *= 1.6
sw = np.array([cw_dict[c] for c in y])

# Stacking meta — shallow LGB
params = dict(
    objective='multiclass', num_class=n_classes, metric='multi_logloss',
    learning_rate=0.03, num_leaves=24, max_depth=4,
    min_child_samples=200, feature_fraction=0.9, bagging_fraction=0.9,
    bagging_freq=5, reg_alpha=0.1, reg_lambda=0.5,
    n_jobs=-1, verbose=-1, seed=SEED,
)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_stack = np.zeros((len(y), n_classes), dtype=np.float32)
test_stack = np.zeros((len(meta_test), n_classes), dtype=np.float32)

log("Training meta-learner...")
for fold, (trn, val) in enumerate(skf.split(meta_train, y), 1):
    dtr = lgb.Dataset(meta_train[trn], y[trn], weight=sw[trn])
    dva = lgb.Dataset(meta_train[val], y[val], reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=2500, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_stack[val] = m.predict(meta_train[val], num_iteration=m.best_iteration)
    test_stack    += m.predict(meta_test, num_iteration=m.best_iteration) / N_FOLDS
    fold_ba = balanced_accuracy_score(y[val], np.argmax(oof_stack[val], axis=1))
    log(f"  Fold {fold} BA={fold_ba:.5f} iter={m.best_iteration}")

# Plain stack BA
ba_stack = balanced_accuracy_score(y, np.argmax(oof_stack, axis=1))
log(f"Stacker raw OOF BA: {ba_stack:.5f}")

# Threshold tuning
best_ba, best_thr = 0, None
for thr in np.arange(0.05, 0.55, 0.01):
    p = np.argmax(oof_stack, axis=1)
    p[oof_stack[:, high_idx] > thr] = high_idx
    s = balanced_accuracy_score(y, p)
    if s > best_ba: best_ba, best_thr = s, thr
log(f"Stacker w/ high-threshold {best_thr:.3f}: OOF BA={best_ba:.5f}")

# Combine stacker with original best blend
log("\nCombining stacker with original blend...")
# Original blend (read from meta JSON if present)
try:
    with open(DIR + "kagglefinal_meta.json") as f:
        meta_json = json.load(f)
    ws = meta_json['weights']
    log(f"Original weights: {ws}")
except Exception:
    ws = {'lgb':0.25,'xgb':0.0,'fh':0.75}

oof_orig = ws['lgb']*oof_lgb + ws['xgb']*oof_xgb + ws['fh']*oof_fh
test_orig = ws['lgb']*test_lgb + ws['xgb']*test_xgb + ws['fh']*test_fh

# Search best mix between stacker and original blend
best = (0, None, None)
for alpha in np.arange(0, 1.01, 0.05):
    blend = alpha*oof_stack + (1-alpha)*oof_orig
    for thr in np.arange(0.05, 0.55, 0.01):
        p = np.argmax(blend, axis=1)
        p[blend[:, high_idx] > thr] = high_idx
        s = balanced_accuracy_score(y, p)
        if s > best[0]: best = (s, alpha, thr)
log(f"Best stack-blend mix: alpha={best[1]:.2f} thr={best[2]:.3f} | OOF BA={best[0]:.5f}")

# Final submission
alpha, thr = best[1], best[2]
final_test = alpha*test_stack + (1-alpha)*test_orig
test_pred = np.argmax(final_test, axis=1)
test_pred[final_test[:, high_idx] > thr] = high_idx

oof_final = alpha*oof_stack + (1-alpha)*oof_orig
oof_pred = np.argmax(oof_final, axis=1)
oof_pred[oof_final[:, high_idx] > thr] = high_idx
final_ba = balanced_accuracy_score(y, oof_pred)
log(f"\n*** FINAL STACKED OOF Balanced Accuracy: {final_ba:.5f} ***\n")
print(classification_report(y, oof_pred, target_names=le.classes_, digits=4))

sub = pd.DataFrame({'id': test['id'], 'Irrigation_Need': le.inverse_transform(test_pred)})
sub.to_csv(DIR + "submission_stacked.csv", index=False)
log(f"Saved: {DIR}submission_stacked.csv")
print(sub['Irrigation_Need'].value_counts())
