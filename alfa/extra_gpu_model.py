"""
Ek model — CatBoost GPU (ana run ile paralel).
Ana run'ın GPU'da boş bıraktığı zamanı kullanır (XGB sadece fold'un %18'inde GPU'da).
Sonuç: oof_cb.npy + test_cb.npy (kagglefinal.py sonrası blend'e eklenir).
"""
import os, time, gc, warnings
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')
DIR = r"c:/Users/LENOVO/Desktop/Aktif Projeler/alfa/"
SEED = 42
N_FOLDS = 5

t0 = time.time()
def log(msg): print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

# 1) Data + FE  (kagglefinal.py'dakiyle aynı feature engineering)
log("Loading...")
train = pd.read_csv(DIR + "train.csv")
test  = pd.read_csv(DIR + "test.csv")
log(f"train {train.shape} | test {test.shape}")

CAT_COLS = ['Soil_Type','Crop_Type','Crop_Growth_Stage','Season',
            'Irrigation_Type','Water_Source','Mulching_Used','Region']

def fe(df):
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
    df['Soil_Moisture_Tier']  = pd.cut(df['Soil_Moisture'], bins=[-np.inf,15,25,35,45,np.inf], labels=[0,1,2,3,4]).astype(np.int8)
    df['Temp_Tier']           = pd.cut(df['Temperature_C'], bins=[-np.inf,18,25,30,35,np.inf], labels=[0,1,2,3,4]).astype(np.int8)
    df['Wind_Tier']           = pd.cut(df['Wind_Speed_kmh'], bins=[-np.inf,5,10,15,np.inf], labels=[0,1,2,3]).astype(np.int8)
    df['CGS_x_Mulch']  = df['Crop_Growth_Stage'].astype(str) + '_' + df['Mulching_Used'].astype(str)
    df['Season_x_CGS'] = df['Season'].astype(str) + '_' + df['Crop_Growth_Stage'].astype(str)
    df['Region_x_Soil'] = df['Region'].astype(str) + '_' + df['Soil_Type'].astype(str)
    df['Source_x_Type'] = df['Water_Source'].astype(str) + '_' + df['Irrigation_Type'].astype(str)
    df['Crop_x_Soil']   = df['Crop_Type'].astype(str) + '_' + df['Soil_Type'].astype(str)
    return df

train_fe = fe(train)
test_fe  = fe(test)
INTERACTION_CATS = ['CGS_x_Mulch','Season_x_CGS','Region_x_Soil','Source_x_Type','Crop_x_Soil']
ALL_CAT_COLS = CAT_COLS + INTERACTION_CATS

y_raw = train_fe['Irrigation_Need']
le = LabelEncoder(); y = le.fit_transform(y_raw)
high_idx = le.transform(['High'])[0]
N_CLASSES = len(le.classes_)
log(f"Classes: {list(le.classes_)} high={high_idx}")

X_full = train_fe.drop(columns=['id','Irrigation_Need'])
X_test = test_fe.drop(columns=['id'])

# Frequency encoding (TE atlandı — CB native categorical zaten yapar)
for c in ALL_CAT_COLS:
    freq = X_full[c].value_counts().to_dict()
    X_full[f"{c}_freq"]  = X_full[c].map(freq).astype(np.float32)
    X_test[f"{c}_freq"]  = X_test[c].map(freq).astype(np.float32).fillna(0)

# CatBoost categoricals as str
for c in ALL_CAT_COLS:
    X_full[c] = X_full[c].astype(str)
    X_test[c] = X_test[c].astype(str)

cat_idx = [X_full.columns.get_loc(c) for c in ALL_CAT_COLS]
log(f"Features: {X_full.shape[1]} | cat_idx count: {len(cat_idx)}")

# Class weights
classes_unique = np.unique(y)
cw = compute_class_weight('balanced', classes=classes_unique, y=y)
cw_dict = dict(zip(classes_unique.tolist(), cw.tolist()))
cw_dict[high_idx] *= 1.6
log(f"Class weights: {cw_dict}")

# CatBoost GPU params
cb_params = dict(
    loss_function='MultiClass',
    iterations=2500,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=3,
    bagging_temperature=0.5,
    border_count=128,
    task_type='GPU',
    devices='0',
    verbose=0,
    early_stopping_rounds=120,
    random_seed=SEED,
    class_weights={int(k): float(v) for k,v in cw_dict.items()},
)

# 5-fold CV
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_cb = np.zeros((len(y), N_CLASSES), dtype=np.float32)
test_cb = np.zeros((len(X_test), N_CLASSES), dtype=np.float32)
fold_scores = []
for fold, (trn, val) in enumerate(skf.split(X_full, y), 1):
    ts = time.time()
    train_pool = Pool(X_full.iloc[trn], y[trn], cat_features=cat_idx)
    val_pool   = Pool(X_full.iloc[val], y[val], cat_features=cat_idx)
    test_pool  = Pool(X_test, cat_features=cat_idx)
    m = CatBoostClassifier(**cb_params)
    m.fit(train_pool, eval_set=val_pool)
    p_val  = m.predict_proba(val_pool)
    p_test = m.predict_proba(test_pool)
    oof_cb[val] = p_val
    test_cb    += p_test / N_FOLDS
    ba = balanced_accuracy_score(y[val], np.argmax(p_val, axis=1))
    fold_scores.append(ba)
    log(f"Fold {fold}: iter={m.best_iteration_} BA={ba:.5f}  ({time.time()-ts:.1f}s)")
    del m, train_pool, val_pool, test_pool; gc.collect()

ba_oof = balanced_accuracy_score(y, np.argmax(oof_cb, axis=1))
log(f"\nCB mean fold BA: {np.mean(fold_scores):.5f} | CB OOF BA: {ba_oof:.5f}")

np.save(DIR + "oof_cb.npy", oof_cb)
np.save(DIR + "test_cb.npy", test_cb)
log(f"Saved oof_cb.npy / test_cb.npy.  Total: {time.time()-t0:.1f}s")
