"""
KAGGLE FINAL — Irrigation Prediction (playground-series-s6e4)
Hedef: yerel CV balanced_accuracy >= 0.98 — HIZLI MOD (≤ 65 dk)

Strateji (kalite korumalı):
  1. Feature engineering — etkileşim, oran, tier, stres-skoru
  2. K-fold target encoding (leakage-free)
  3. Frequency encoding
  4. LightGBM (Optuna-tuned, native categoricals) — 5-fold CPU
  5. XGBoost — 5-fold GPU  (LGB CPU ile PARALEL çalışır, hız kazanırız)
  6. Frank-Hall ordinal LightGBM (binary-1 + binary-2) — 5-fold CPU
  7. Threshold + ağırlık joint optimization
  8. Pseudo-labeling (yüksek-confident → +train, LGB retrain)
  9. Stacking meta-learner (LGB+XGB+FH OOF + raw → 2. seviye LGB)
"""

import os, time, json, gc, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')

DIR = r"c:/Users/LENOVO/Desktop/Aktif Projeler/alfa/"
QUICK = os.environ.get("QUICK", "0") == "1"
N_FOLDS = 3 if QUICK else 5
SEED = 42
USE_PSEUDO = (not QUICK)
PSEUDO_PASSES = 1  # tek pass — yeterli ve hızlı

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

# Fast numpy-only balanced accuracy (sklearn'den ~5-10x hızlı)
def fast_ba(y_true, y_pred, n_classes):
    recalls = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        m = y_true == c
        if m.sum() == 0:
            recalls[c] = 0
        else:
            recalls[c] = (y_pred[m] == c).mean()
    return recalls.mean()

# =====================================================================
# 1. DATA
# =====================================================================
log("Loading data...")
train = pd.read_csv(DIR + "train.csv")
test  = pd.read_csv(DIR + "test.csv")
log(f"train {train.shape} | test {test.shape}")

CAT_COLS = ['Soil_Type','Crop_Type','Crop_Growth_Stage','Season',
            'Irrigation_Type','Water_Source','Mulching_Used','Region']

# =====================================================================
# 2. FEATURE ENGINEERING
# =====================================================================
def feature_engineering(df):
    df = df.copy()
    df['Is_Active_Growth']    = df['Crop_Growth_Stage'].isin(['Flowering','Vegetative']).astype('int8')
    df['No_Mulching']         = (df['Mulching_Used']=='No').astype('int8')
    df['Mulch_x_Active']      = df['Is_Active_Growth'] * df['No_Mulching']
    df['Dry_Soil']            = (df['Soil_Moisture']<25).astype('int8')
    df['Very_Dry_Soil']       = (df['Soil_Moisture']<15).astype('int8')
    df['Wet_Soil']            = (df['Soil_Moisture']>40).astype('int8')
    df['Hot']                 = (df['Temperature_C']>30).astype('int8')
    df['Very_Hot']            = (df['Temperature_C']>34).astype('int8')
    df['Windy']               = (df['Wind_Speed_kmh']>12).astype('int8')
    df['Heavy_Rain']          = (df['Rainfall_mm']>1500).astype('int8')
    df['Low_Rain']            = (df['Rainfall_mm']<300).astype('int8')

    df['Drought_Stress']      = df['Dry_Soil'] * df['Hot']
    df['Severe_Drought']      = df['Very_Dry_Soil'] * df['Very_Hot']
    df['Risk_Score']          = df['Dry_Soil'] + df['Hot'] + df['Windy'] + df['Low_Rain'] + df['Is_Active_Growth']
    df['Mega_Risk']           = df['Severe_Drought'] * df['Windy'] * df['Is_Active_Growth']

    df['Heat_Load']           = df['Temperature_C'] * df['Sunlight_Hours']
    df['Wind_Evap']           = df['Wind_Speed_kmh'] * (100 - df['Humidity']) / 100
    df['Evap_Proxy']          = df['Temperature_C'] * df['Sunlight_Hours'] / (df['Humidity'] + 1)
    df['Moisture_per_Rain']   = df['Soil_Moisture'] / (df['Rainfall_mm']/100 + 1)
    df['Rain_Deficit']        = (2500 - df['Rainfall_mm']).clip(lower=0)
    df['Moisture_Stress']     = df['Rain_Deficit'] / (df['Soil_Moisture'] + 1)
    df['Soil_Fertility']      = df['Soil_Moisture'] * df['Organic_Carbon']
    df['Wind_x_Temp']         = df['Wind_Speed_kmh'] * df['Temperature_C']
    df['Evap_Stress']         = df['Temperature_C'] - df['Humidity'] - df['Rainfall_mm']/10
    df['Prev_Irr_per_Area']   = df['Previous_Irrigation_mm'] / (df['Field_Area_hectare'] + 1)
    df['Wind_x_DrySoil']      = df['Wind_Speed_kmh'] * df['Dry_Soil']
    df['Temp_minus_pH']       = df['Temperature_C'] - df['Soil_pH']*5
    df['EC_x_Moisture']       = df['Electrical_Conductivity'] * df['Soil_Moisture']

    df['Soil_Moisture_Tier']  = pd.cut(df['Soil_Moisture'],
                                       bins=[-np.inf,15,25,35,45,np.inf],
                                       labels=[0,1,2,3,4]).astype(np.int8)
    df['Temp_Tier']           = pd.cut(df['Temperature_C'],
                                       bins=[-np.inf,18,25,30,35,np.inf],
                                       labels=[0,1,2,3,4]).astype(np.int8)
    df['Wind_Tier']           = pd.cut(df['Wind_Speed_kmh'],
                                       bins=[-np.inf,5,10,15,np.inf],
                                       labels=[0,1,2,3]).astype(np.int8)

    df['CGS_x_Mulch']  = df['Crop_Growth_Stage'].astype(str) + '_' + df['Mulching_Used'].astype(str)
    df['Season_x_CGS'] = df['Season'].astype(str) + '_' + df['Crop_Growth_Stage'].astype(str)
    df['Region_x_Soil'] = df['Region'].astype(str) + '_' + df['Soil_Type'].astype(str)
    df['Source_x_Type'] = df['Water_Source'].astype(str) + '_' + df['Irrigation_Type'].astype(str)
    df['Crop_x_Soil']   = df['Crop_Type'].astype(str) + '_' + df['Soil_Type'].astype(str)
    return df

log("Feature engineering...")
train_fe = feature_engineering(train)
test_fe  = feature_engineering(test)

INTERACTION_CATS = ['CGS_x_Mulch','Season_x_CGS','Region_x_Soil','Source_x_Type','Crop_x_Soil']
ALL_CAT_COLS = CAT_COLS + INTERACTION_CATS

y_raw = train_fe['Irrigation_Need']
le = LabelEncoder()
y = le.fit_transform(y_raw)
high_idx = le.transform(['High'])[0]
low_idx  = le.transform(['Low'])[0]
med_idx  = le.transform(['Medium'])[0]
log(f"Classes: {list(le.classes_)} | high={high_idx} low={low_idx} med={med_idx}")

X_full = train_fe.drop(columns=['id','Irrigation_Need'])
X_test = test_fe.drop(columns=['id'])
log(f"Total features: {X_full.shape[1]}")

# =====================================================================
# 3. K-FOLD TARGET ENCODING + FREQUENCY ENCODING
# =====================================================================
def add_kfold_te(X_train, y_arr, X_test, cat_cols, n_splits=5, seed=42, smoothing=30.0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_classes = len(np.unique(y_arr))
    out_train = X_train.copy()
    out_test  = X_test.copy()
    full = X_train.copy()
    full['__y'] = y_arr
    for c in cat_cols:
        new_cols = {f"{c}_te_{k}": np.zeros(len(X_train), dtype=np.float32) for k in range(n_classes)}
        for trn, val in skf.split(X_train, y_arr):
            tmp = X_train.iloc[trn].copy()
            tmp['__y'] = y_arr[trn]
            global_means = {k: (y_arr[trn]==k).mean() for k in range(n_classes)}
            grouped = tmp.groupby(c, observed=True)['__y']
            counts = grouped.count()
            for k in range(n_classes):
                sums = grouped.apply(lambda s, kk=k: (s==kk).sum())
                te = (sums + smoothing*global_means[k]) / (counts + smoothing)
                vals = X_train.iloc[val][c].map(te.to_dict()).astype(np.float32)
                new_cols[f"{c}_te_{k}"][val] = vals.fillna(global_means[k]).values
        for k, arr in new_cols.items():
            out_train[k] = arr
        global_means_full = {k: (y_arr==k).mean() for k in range(n_classes)}
        grouped_full = full.groupby(c, observed=True)['__y']
        counts_full = grouped_full.count()
        for k in range(n_classes):
            sums_full = grouped_full.apply(lambda s, kk=k: (s==kk).sum())
            te = (sums_full + smoothing*global_means_full[k]) / (counts_full + smoothing)
            out_test[f"{c}_te_{k}"] = X_test[c].map(te.to_dict()).astype(np.float32).fillna(global_means_full[k])
    return out_train, out_test

TE_TARGETS = ['Crop_Growth_Stage','Mulching_Used','CGS_x_Mulch','Season_x_CGS',
              'Region_x_Soil','Source_x_Type','Crop_x_Soil']

log("K-fold target encoding (leakage-free)...")
X_full, X_test = add_kfold_te(X_full, y, X_test, TE_TARGETS, n_splits=5, seed=42, smoothing=30.0)
log(f"After TE: {X_full.shape[1]} features")

log("Frequency encoding...")
for c in ALL_CAT_COLS:
    freq = X_full[c].value_counts().to_dict()
    X_full[f"{c}_freq"]  = X_full[c].map(freq).astype(np.float32)
    X_test[f"{c}_freq"]  = X_test[c].map(freq).astype(np.float32).fillna(0)
log(f"After freq: {X_full.shape[1]} features")

for c in ALL_CAT_COLS:
    X_full[c] = X_full[c].astype('category')
    X_test[c] = pd.Categorical(X_test[c], categories=X_full[c].cat.categories)

# =====================================================================
# 4. CLASS WEIGHTS
# =====================================================================
classes = np.unique(y)
N_CLASSES = len(classes)
class_weights = compute_class_weight('balanced', classes=classes, y=y)
class_weight_dict = dict(zip(classes.tolist(), class_weights.tolist()))
class_weight_dict[high_idx] *= 1.6
sample_weights_full = np.array([class_weight_dict[c] for c in y])
log(f"Class weights: {class_weight_dict}")

# =====================================================================
# 5. CV — LGB(CPU) + XGB(GPU) || Frank-Hall(CPU)
# =====================================================================
oof_lgb = np.zeros((len(y), N_CLASSES), dtype=np.float32)
oof_xgb = np.zeros((len(y), N_CLASSES), dtype=np.float32)
oof_fh  = np.zeros((len(y), N_CLASSES), dtype=np.float32)
test_lgb = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)
test_xgb = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)
test_fh  = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)

lgb_params_base = dict(
    objective='multiclass', num_class=N_CLASSES, metric='multi_logloss',
    learning_rate=0.053, num_leaves=134, max_depth=4,
    min_child_samples=129, feature_fraction=0.582,
    bagging_fraction=0.969, bagging_freq=8,
    reg_alpha=0.0018, reg_lambda=0.0035,
    n_jobs=-1, verbose=-1, seed=SEED,
)
lgb_params_fh = dict(
    objective='binary', metric='binary_logloss',
    learning_rate=0.053, num_leaves=134, max_depth=4,
    min_child_samples=129, feature_fraction=0.582,
    bagging_fraction=0.969, bagging_freq=8,
    reg_alpha=0.0018, reg_lambda=0.0035,
    n_jobs=-1, verbose=-1, seed=SEED,
)
xgb_params_base = dict(
    objective='multi:softprob', num_class=N_CLASSES, eval_metric='mlogloss',
    tree_method='hist', device='cuda',
    max_depth=7, learning_rate=0.05, min_child_weight=5,
    subsample=0.85, colsample_bytree=0.8,
    gamma=0.05, reg_alpha=0.05, reg_lambda=0.5, verbosity=0,
    seed=SEED,
)

label_to_ord = {low_idx: 0, med_idx: 1, high_idx: 2}
y_ord = np.array([label_to_ord[v] for v in y])
y_bin1 = (y_ord > 0).astype(np.int8)
y_bin2 = (y_ord > 1).astype(np.int8)

def train_lgb_multiclass(X_tr, y_tr, w_tr, X_val, y_val, X_test):
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=ALL_CAT_COLS)
    dva = lgb.Dataset(X_val, label=y_val, categorical_feature=ALL_CAT_COLS, reference=dtr)
    m = lgb.train(lgb_params_base, dtr, num_boost_round=4000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(120, verbose=False)])
    p_val  = m.predict(X_val, num_iteration=m.best_iteration).astype(np.float32)
    p_test = m.predict(X_test, num_iteration=m.best_iteration).astype(np.float32)
    return m.best_iteration, p_val, p_test

def train_xgb(X_tr, y_tr, w_tr, X_val, y_val, X_test):
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True)
    dva = xgb.DMatrix(X_val, label=y_val, enable_categorical=True)
    m = xgb.train(xgb_params_base, dtr, num_boost_round=2500,
                  evals=[(dva,'val')], early_stopping_rounds=120, verbose_eval=False)
    best = m.best_iteration + 1
    p_val  = m.predict(dva, iteration_range=(0, best)).reshape(-1, N_CLASSES).astype(np.float32)
    dte = xgb.DMatrix(X_test, enable_categorical=True)
    p_test = m.predict(dte, iteration_range=(0, best)).reshape(-1, N_CLASSES).astype(np.float32)
    return best, p_val, p_test

def train_fh(X_tr, y_bin1_tr, y_bin1_val, y_bin2_tr, y_bin2_val, X_val, X_test):
    # P1
    dtr1 = lgb.Dataset(X_tr, y_bin1_tr, categorical_feature=ALL_CAT_COLS)
    dva1 = lgb.Dataset(X_val, y_bin1_val, categorical_feature=ALL_CAT_COLS, reference=dtr1)
    m1 = lgb.train(lgb_params_fh, dtr1, num_boost_round=3000, valid_sets=[dva1],
                   callbacks=[lgb.early_stopping(100, verbose=False)])
    p1_val  = m1.predict(X_val, num_iteration=m1.best_iteration)
    p1_test = m1.predict(X_test, num_iteration=m1.best_iteration)
    del m1, dtr1, dva1; gc.collect()
    # P2
    dtr2 = lgb.Dataset(X_tr, y_bin2_tr, categorical_feature=ALL_CAT_COLS)
    dva2 = lgb.Dataset(X_val, y_bin2_val, categorical_feature=ALL_CAT_COLS, reference=dtr2)
    m2 = lgb.train(lgb_params_fh, dtr2, num_boost_round=3000, valid_sets=[dva2],
                   callbacks=[lgb.early_stopping(100, verbose=False)])
    p2_val  = m2.predict(X_val, num_iteration=m2.best_iteration)
    p2_test = m2.predict(X_test, num_iteration=m2.best_iteration)
    del m2, dtr2, dva2; gc.collect()
    fh_val = np.zeros((len(X_val), N_CLASSES), dtype=np.float32)
    fh_val[:, low_idx]  = 1 - p1_val
    fh_val[:, med_idx]  = p1_val * (1 - p2_val)
    fh_val[:, high_idx] = p1_val * p2_val
    fh_test = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)
    fh_test[:, low_idx]  = 1 - p1_test
    fh_test[:, med_idx]  = p1_test * (1 - p2_test)
    fh_test[:, high_idx] = p1_test * p2_test
    return fh_val, fh_test

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
fold_scores_lgb, fold_scores_xgb, fold_scores_fh = [], [], []

for fold, (trn, val) in enumerate(skf.split(X_full, y), 1):
    log(f"  Fold {fold}/{N_FOLDS}")
    X_tr, X_val = X_full.iloc[trn], X_full.iloc[val]
    y_tr, y_val = y[trn], y[val]
    w_tr = sample_weights_full[trn]

    # --- Phase A: LGB CPU || XGB GPU paralel  (resource non-overlapping) ---
    ts = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_lgb = ex.submit(train_lgb_multiclass, X_tr, y_tr, w_tr, X_val, y_val, X_test)
        fut_xgb = ex.submit(train_xgb, X_tr, y_tr, w_tr, X_val, y_val, X_test)
        lgb_best, p_lgb_val, p_lgb_test = fut_lgb.result()
        xgb_best, p_xgb_val, p_xgb_test = fut_xgb.result()
    oof_lgb[val] = p_lgb_val; test_lgb += p_lgb_test / N_FOLDS
    oof_xgb[val] = p_xgb_val; test_xgb += p_xgb_test / N_FOLDS
    ba_lgb = balanced_accuracy_score(y_val, np.argmax(p_lgb_val, axis=1))
    ba_xgb = balanced_accuracy_score(y_val, np.argmax(p_xgb_val, axis=1))
    fold_scores_lgb.append(ba_lgb); fold_scores_xgb.append(ba_xgb)
    log(f"    LGB iter={lgb_best} BA={ba_lgb:.5f} | XGB iter={xgb_best} BA={ba_xgb:.5f}  ({time.time()-ts:.1f}s parallel)")
    gc.collect()

    # --- Phase B: Frank-Hall (CPU) ---
    ts = time.time()
    fh_val, fh_test = train_fh(X_tr, y_bin1[trn], y_bin1[val],
                                y_bin2[trn], y_bin2[val], X_val, X_test)
    oof_fh[val] = fh_val; test_fh += fh_test / N_FOLDS
    ba_fh = balanced_accuracy_score(y_val, np.argmax(fh_val, axis=1))
    fold_scores_fh.append(ba_fh)
    log(f"    FH  BA={ba_fh:.5f}  ({time.time()-ts:.1f}s)")
    gc.collect()

log(f"LGB mean fold BA: {np.mean(fold_scores_lgb):.5f}")
log(f"XGB mean fold BA: {np.mean(fold_scores_xgb):.5f}")
log(f"FH  mean fold BA: {np.mean(fold_scores_fh):.5f}")
ba_lgb_oof = fast_ba(y, np.argmax(oof_lgb, axis=1), N_CLASSES)
ba_xgb_oof = fast_ba(y, np.argmax(oof_xgb, axis=1), N_CLASSES)
ba_fh_oof  = fast_ba(y, np.argmax(oof_fh, axis=1), N_CLASSES)
log(f"LGB OOF BA: {ba_lgb_oof:.5f}")
log(f"XGB OOF BA: {ba_xgb_oof:.5f}")
log(f"FH  OOF BA: {ba_fh_oof:.5f}")

# Çekirdek CV bitti — OOF arrays'i hemen kaydet (tekrar kaybetmeyiz)
np.save(DIR + "oof_lgb.npy", oof_lgb)
np.save(DIR + "oof_xgb.npy", oof_xgb)
np.save(DIR + "oof_fh.npy",  oof_fh)
np.save(DIR + "test_lgb.npy", test_lgb)
np.save(DIR + "test_xgb.npy", test_xgb)
np.save(DIR + "test_fh.npy",  test_fh)
log("Saved OOF/test arrays after CV.")

# =====================================================================
# 6. ENSEMBLE WEIGHT + THRESHOLD JOINT TUNING (3-way)
# =====================================================================
def search_blend3(oof_lgb, oof_xgb, oof_fh, y, high_idx, n_grid=21):
    """Hızlı 3-yönlü blend search — fast_ba kullanır, argmax 1 kere hesaplanır."""
    best = (0, None, None, None, None)
    grids = np.linspace(0, 1, n_grid)
    thrs  = np.arange(0.05, 0.55, 0.01)
    for w0 in grids:
        for w1 in grids:
            w2 = 1 - w0 - w1
            if w2 < -1e-9 or w2 > 1+1e-9: continue
            w2 = max(0, min(1, w2))
            blend = w0*oof_lgb + w1*oof_xgb + w2*oof_fh
            argmax_pred = np.argmax(blend, axis=1)
            high_proba  = blend[:, high_idx]
            for thr in thrs:
                p = argmax_pred.copy()
                p[high_proba > thr] = high_idx
                s = fast_ba(y, p, N_CLASSES)
                if s > best[0]: best = (s, w0, w1, w2, thr)
    return best

log("Ensemble weight + threshold search (3-way)...")
best = search_blend3(oof_lgb, oof_xgb, oof_fh, y, high_idx)
best_score, w_lgb, w_xgb, w_fh, thr = best
log(f"Initial blend: lgb={w_lgb:.3f} xgb={w_xgb:.3f} fh={w_fh:.3f} thr={thr:.3f} | OOF BA={best_score:.5f}")

# =====================================================================
# 7. PSEUDO-LABEL (multi-pass, sadece LGB retrain)
# =====================================================================
def make_test_blend3(test_lgb, test_xgb, test_fh, w_lgb, w_xgb, w_fh):
    return w_lgb*test_lgb + w_xgb*test_xgb + w_fh*test_fh

if USE_PSEUDO:
    for pass_id in range(1, PSEUDO_PASSES+1):
        log(f"Pseudo-labeling pass {pass_id}/{PSEUDO_PASSES}...")
        test_blend = make_test_blend3(test_lgb, test_xgb, test_fh, w_lgb, w_xgb, w_fh)
        test_max = test_blend.max(axis=1)
        test_pseudo = np.argmax(test_blend, axis=1)
        test_pseudo[test_blend[:, high_idx] > thr] = high_idx
        conf_th = 0.95 if pass_id == 1 else 0.97
        pseudo_mask = test_max > conf_th
        log(f"  conf>{conf_th}: accept {pseudo_mask.sum():,} ({pseudo_mask.mean()*100:.1f}%)")

        if pseudo_mask.sum() < 5000:
            log("  Not enough — skipping")
            break

        X_pseudo = X_test.iloc[pseudo_mask].copy()
        y_pseudo = test_pseudo[pseudo_mask]
        w_pseudo = np.array([class_weight_dict[c]*0.5 for c in y_pseudo])

        oof_lgb2 = np.zeros((len(y), N_CLASSES), dtype=np.float32)
        test_lgb2 = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)
        skf2 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for fold, (trn, val) in enumerate(skf2.split(X_full, y), 1):
            ts = time.time()
            X_tr_ext = pd.concat([X_full.iloc[trn], X_pseudo], ignore_index=False)
            y_tr_ext = np.concatenate([y[trn], y_pseudo])
            w_tr_ext = np.concatenate([sample_weights_full[trn], w_pseudo])
            dtr = lgb.Dataset(X_tr_ext, label=y_tr_ext, weight=w_tr_ext,
                              categorical_feature=ALL_CAT_COLS)
            dva = lgb.Dataset(X_full.iloc[val], label=y[val],
                              categorical_feature=ALL_CAT_COLS, reference=dtr)
            m = lgb.train(lgb_params_base, dtr, num_boost_round=4000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(120, verbose=False)])
            oof_lgb2[val] = m.predict(X_full.iloc[val], num_iteration=m.best_iteration).astype(np.float32)
            test_lgb2    += m.predict(X_test, num_iteration=m.best_iteration).astype(np.float32) / N_FOLDS
            log(f"    Pseudo p{pass_id} fold {fold}: iter={m.best_iteration}  ({time.time()-ts:.1f}s)")
            del m, dtr, dva; gc.collect()

        oof_lgb = oof_lgb2
        test_lgb = test_lgb2
        ba_after = fast_ba(y, np.argmax(oof_lgb, axis=1), N_CLASSES)
        log(f"  Pseudo p{pass_id} LGB OOF BA: {ba_after:.5f}")
        np.save(DIR + "oof_lgb.npy", oof_lgb)
        np.save(DIR + "test_lgb.npy", test_lgb)
        new = search_blend3(oof_lgb, oof_xgb, oof_fh, y, high_idx)
        new_score, w_lgb, w_xgb, w_fh, thr = new
        log(f"  Pseudo p{pass_id} blend: lgb={w_lgb:.3f} xgb={w_xgb:.3f} fh={w_fh:.3f} thr={thr:.3f} | OOF BA={new_score:.5f}")
        if new_score < best_score - 0.001:
            log("  Pseudo regressed — keeping previous blend")
            break
        best_score = new_score

# =====================================================================
# 8. STACKING META-LEARNER (3 model OOF + raw features)
# =====================================================================
log("Stacking meta-learner...")
raw_features = ['Soil_Moisture','Temperature_C','Wind_Speed_kmh','Rainfall_mm',
                'Sunlight_Hours','Humidity','Soil_pH','Organic_Carbon',
                'Previous_Irrigation_mm','Field_Area_hectare']
X_raw_tr = train_fe[raw_features].values.astype(np.float32)
X_raw_te = test_fe[raw_features].values.astype(np.float32)
meta_train = np.hstack([oof_lgb, oof_xgb, oof_fh, X_raw_tr]).astype(np.float32)
meta_test  = np.hstack([test_lgb, test_xgb, test_fh, X_raw_te]).astype(np.float32)
log(f"Meta features: train {meta_train.shape}, test {meta_test.shape}")

stack_params = dict(
    objective='multiclass', num_class=N_CLASSES, metric='multi_logloss',
    learning_rate=0.03, num_leaves=24, max_depth=4,
    min_child_samples=200, feature_fraction=0.9, bagging_fraction=0.9,
    bagging_freq=5, reg_alpha=0.1, reg_lambda=0.5,
    n_jobs=-1, verbose=-1, seed=SEED,
)
oof_stack = np.zeros((len(y), N_CLASSES), dtype=np.float32)
test_stack = np.zeros((len(meta_test), N_CLASSES), dtype=np.float32)
skf3 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for fold, (trn, val) in enumerate(skf3.split(meta_train, y), 1):
    ts = time.time()
    dtr = lgb.Dataset(meta_train[trn], y[trn], weight=sample_weights_full[trn])
    dva = lgb.Dataset(meta_train[val], y[val], reference=dtr)
    m = lgb.train(stack_params, dtr, num_boost_round=2500, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
    oof_stack[val] = m.predict(meta_train[val], num_iteration=m.best_iteration)
    test_stack    += m.predict(meta_test, num_iteration=m.best_iteration) / N_FOLDS
    log(f"  Stack fold {fold}: iter={m.best_iteration}  ({time.time()-ts:.1f}s)")
    del m, dtr, dva; gc.collect()

# Search best mix between stacker and primary blend
log("Searching stacker × primary mix...")
oof_primary = w_lgb*oof_lgb + w_xgb*oof_xgb + w_fh*oof_fh
test_primary = make_test_blend3(test_lgb, test_xgb, test_fh, w_lgb, w_xgb, w_fh)
best_mix = (0, None, None)
for alpha in np.arange(0, 1.01, 0.025):
    blend = alpha*oof_stack + (1-alpha)*oof_primary
    argmax_pred = np.argmax(blend, axis=1)
    high_proba = blend[:, high_idx]
    for thr_ in np.arange(0.05, 0.55, 0.01):
        p = argmax_pred.copy()
        p[high_proba > thr_] = high_idx
        s = fast_ba(y, p, N_CLASSES)
        if s > best_mix[0]: best_mix = (s, alpha, thr_)
final_score, alpha, thr_final = best_mix
log(f"Final mix: alpha_stack={alpha:.3f} thr={thr_final:.3f} | OOF BA={final_score:.5f}")

if best_score > final_score:
    log(f"Primary blend (alpha=0) wins ({best_score:.5f}) — using primary")
    final_score, alpha, thr_final = best_score, 0.0, thr

# =====================================================================
# 9. FINAL SUBMISSION
# =====================================================================
oof_final = alpha*oof_stack + (1-alpha)*oof_primary
oof_pred = np.argmax(oof_final, axis=1)
oof_pred[oof_final[:, high_idx] > thr_final] = high_idx

test_final = alpha*test_stack + (1-alpha)*test_primary
test_pred = np.argmax(test_final, axis=1)
test_pred[test_final[:, high_idx] > thr_final] = high_idx

ba_final = fast_ba(y, oof_pred, N_CLASSES)
log(f"\n*** FINAL OOF Balanced Accuracy: {ba_final:.5f} ***\n")
print(classification_report(y, oof_pred, target_names=le.classes_, digits=4))

sub = pd.DataFrame({'id': test['id'], 'Irrigation_Need': le.inverse_transform(test_pred)})
sub.to_csv(DIR + "submission.csv", index=False)
log(f"Submission saved: {DIR}submission.csv")
print(sub['Irrigation_Need'].value_counts())

# Save artifacts
np.save(DIR + "oof_lgb.npy", oof_lgb)
np.save(DIR + "oof_xgb.npy", oof_xgb)
np.save(DIR + "oof_fh.npy", oof_fh)
np.save(DIR + "oof_stack.npy", oof_stack)
np.save(DIR + "test_lgb.npy", test_lgb)
np.save(DIR + "test_xgb.npy", test_xgb)
np.save(DIR + "test_fh.npy", test_fh)
np.save(DIR + "test_stack.npy", test_stack)

with open(DIR + "kagglefinal_meta.json","w") as f:
    json.dump({
        'final_oof_balanced_accuracy': float(ba_final),
        'w_lgb': float(w_lgb), 'w_xgb': float(w_xgb), 'w_fh': float(w_fh),
        'high_threshold': float(thr_final),
        'alpha_stack': float(alpha),
        'pseudo_passes': PSEUDO_PASSES,
        'features': X_full.shape[1],
        'lgb_oof': float(ba_lgb_oof),
        'xgb_oof': float(ba_xgb_oof),
        'fh_oof': float(ba_fh_oof),
    }, f, indent=2)
log(f"Total runtime: {time.time()-t0:.1f}s")
