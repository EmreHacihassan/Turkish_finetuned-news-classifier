"""
Yedek bileşenler:
  • Frank-Hall ordinal decomposition (binary-1 + binary-2 → joint score)
  • High-specific binary detector (azınlık recall'a odaklı)
  • Stacking meta-learner (LogReg / LGB)

Ana kagglefinal.py'a entegre edilir, eğer 0.98 hedefi karşılanmazsa.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def frank_hall_predictions(X_full, y, X_test, ALL_CAT_COLS, n_folds=5, seed=42, lgb_params=None):
    """
    Ordinal target Low(1) < Medium(2) < High(0=High_idx? — reorder ediliyor).
    Burada y'yi ordinal_y = (Low=0, Medium=1, High=2) olarak yeniden eşleyip
    iki binary problem öğreniyoruz:
      P(target > Low)    binary classifier
      P(target > Medium) binary classifier
    Joint score = [1 - P1, P1 * (1 - P2), P1 * P2]  → softmax tarzı 3-class proba.
    """
    if lgb_params is None:
        lgb_params = dict(
            objective='binary', metric='binary_logloss',
            learning_rate=0.04, num_leaves=180, min_child_samples=80,
            feature_fraction=0.8, bagging_fraction=0.85, bagging_freq=5,
            reg_alpha=0.05, reg_lambda=0.1, n_jobs=-1, verbose=-1, seed=seed,
        )
    # Ordinal-style: 0=Low, 1=Medium, 2=High
    label_to_ord = {1: 0, 2: 1, 0: 2}  # original idx (High=0,Low=1,Med=2) → ordinal 0..2
    y_ord = np.array([label_to_ord[v] for v in y])

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_p1 = np.zeros(len(y))
    oof_p2 = np.zeros(len(y))
    test_p1 = np.zeros(len(X_test))
    test_p2 = np.zeros(len(X_test))

    for fold, (trn, val) in enumerate(skf.split(X_full, y_ord), 1):
        for level, oof_arr, test_arr in [(0, oof_p1, test_p1), (1, oof_p2, test_p2)]:
            y_bin = (y_ord > level).astype(np.int8)
            dtr = lgb.Dataset(X_full.iloc[trn], y_bin[trn], categorical_feature=ALL_CAT_COLS)
            dva = lgb.Dataset(X_full.iloc[val], y_bin[val], categorical_feature=ALL_CAT_COLS, reference=dtr)
            m = lgb.train(lgb_params, dtr, num_boost_round=3000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(80, verbose=False)])
            oof_arr[val] = m.predict(X_full.iloc[val], num_iteration=m.best_iteration)
            test_arr   += m.predict(X_test, num_iteration=m.best_iteration) / n_folds

    # 3-class proba (orig idx: High=0, Low=1, Med=2)
    oof_proba = np.zeros((len(y), 3), dtype=np.float32)
    oof_proba[:, 1] = 1 - oof_p1                       # Low
    oof_proba[:, 2] = oof_p1 * (1 - oof_p2)            # Medium
    oof_proba[:, 0] = oof_p1 * oof_p2                  # High

    test_proba = np.zeros((len(X_test), 3), dtype=np.float32)
    test_proba[:, 1] = 1 - test_p1
    test_proba[:, 2] = test_p1 * (1 - test_p2)
    test_proba[:, 0] = test_p1 * test_p2
    return oof_proba, test_proba


def high_detector(X_full, y, X_test, ALL_CAT_COLS, high_idx=0, n_folds=5, seed=42):
    """High'a-özel binary detector — agresif class weight."""
    y_high = (y == high_idx).astype(np.int8)
    pos_w = (1 - y_high.mean()) / y_high.mean()  # ~30
    params = dict(
        objective='binary', metric='auc,binary_logloss',
        learning_rate=0.03, num_leaves=160, min_child_samples=60,
        feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=5,
        reg_alpha=0.1, reg_lambda=0.2, scale_pos_weight=pos_w,
        n_jobs=-1, verbose=-1, seed=seed,
    )
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    test_p = np.zeros(len(X_test))
    for trn, val in skf.split(X_full, y_high):
        dtr = lgb.Dataset(X_full.iloc[trn], y_high[trn], categorical_feature=ALL_CAT_COLS)
        dva = lgb.Dataset(X_full.iloc[val], y_high[val], categorical_feature=ALL_CAT_COLS, reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(80, verbose=False)])
        oof[val] = m.predict(X_full.iloc[val], num_iteration=m.best_iteration)
        test_p  += m.predict(X_test, num_iteration=m.best_iteration) / n_folds
    return oof, test_p


def stacking_meta(oof_features, test_features, y, n_folds=5, seed=42):
    """
    Stacking meta-learner — OOF probas ve ekstra feature'lardan üst-model eğit.
    oof_features: (n_train, n_meta_features)  zaten OOF olmalı (leakage-free)
    test_features: (n_test,  n_meta_features)
    return oof_pred_proba, test_pred_proba
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n_classes = len(np.unique(y))
    oof_pred = np.zeros((len(y), n_classes))
    test_pred = np.zeros((len(test_features), n_classes))
    params = dict(
        objective='multiclass', num_class=n_classes, metric='multi_logloss',
        learning_rate=0.03, num_leaves=32, max_depth=4,
        min_child_samples=200, feature_fraction=0.9, bagging_fraction=0.9,
        bagging_freq=5, reg_alpha=0.1, reg_lambda=0.5,
        n_jobs=-1, verbose=-1, seed=seed,
    )
    for trn, val in skf.split(oof_features, y):
        dtr = lgb.Dataset(oof_features[trn], y[trn])
        dva = lgb.Dataset(oof_features[val], y[val], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_pred[val] = m.predict(oof_features[val], num_iteration=m.best_iteration)
        test_pred    += m.predict(test_features, num_iteration=m.best_iteration) / n_folds
    return oof_pred, test_pred
