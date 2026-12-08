"""Hızlı smoke test — tek-fold LGB, native categoricals."""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score

t0 = time.time()
DIR = r"c:/Users/LENOVO/Desktop/Aktif Projeler/alfa/"
train = pd.read_csv(DIR + "train.csv")
test  = pd.read_csv(DIR + "test.csv")
print(f"Loaded train {train.shape} test {test.shape} in {time.time()-t0:.1f}s")

CAT_COLS = ['Soil_Type','Crop_Type','Crop_Growth_Stage','Season',
            'Irrigation_Type','Water_Source','Mulching_Used','Region']

y_raw = train['Irrigation_Need']
le = LabelEncoder()
y = le.fit_transform(y_raw)
print('Classes:', list(le.classes_))

X = train.drop(columns=['id','Irrigation_Need']).copy()
Xt = test.drop(columns=['id']).copy()

for c in CAT_COLS:
    X[c] = X[c].astype('category')
    Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)

# Hızlı tek fold 80/20 split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
trn_idx, val_idx = next(iter(skf.split(X, y)))
X_tr, X_val = X.iloc[trn_idx], X.iloc[val_idx]
y_tr, y_val = y[trn_idx], y[val_idx]

t1 = time.time()
params = dict(
    objective='multiclass', num_class=3, metric='multi_logloss',
    learning_rate=0.05, num_leaves=128, max_depth=-1,
    min_child_samples=80, feature_fraction=0.9, bagging_fraction=0.9,
    bagging_freq=5, reg_alpha=0.01, reg_lambda=0.01,
    n_jobs=-1, verbose=-1, seed=42,
)

dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=CAT_COLS)
dval   = lgb.Dataset(X_val, label=y_val, categorical_feature=CAT_COLS, reference=dtrain)
model = lgb.train(params, dtrain, num_boost_round=1500, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)])
preds = np.argmax(model.predict(X_val, num_iteration=model.best_iteration), axis=1)
ba = balanced_accuracy_score(y_val, preds)
print(f"\nFold-1 baseline (native cat, {model.best_iteration} iters): {ba:.5f}")
print(f"Train time: {time.time()-t1:.1f}s | Total: {time.time()-t0:.1f}s")
