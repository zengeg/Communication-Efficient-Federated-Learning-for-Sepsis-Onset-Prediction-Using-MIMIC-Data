!pip install --quiet google-cloud-bigquery pandas

from google.colab import auth
auth.authenticate_user()

from google.cloud import bigquery
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

PROJECT_ID = "project-6628e315-e00a-4f23-a62"
client = bigquery.Client(project=PROJECT_ID)

OUTPUT_DIR = '/content/sepsis_output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

DERIVED = 'physionet-data.mimiciv_3_1_derived'
HOSP = 'physionet-data.mimiciv_3_1_hosp'
ICU = 'physionet-data.mimiciv_3_1_icu'

def run_query(sql, desc=""):
    if desc:
        print(f"Querying: {desc}...")
    df = client.query(sql).to_dataframe()
    print(f"  → {len(df)} rows, {len(df.columns)} cols")
    return df

print("Authenticated and connected to BigQuery.")

cohort = run_query(f"""
SELECT
    icu.subject_id,
    icu.hadm_id,
    icu.stay_id,
    icu.gender,
    icu.admission_age AS age,
    icu.icu_intime AS intime,
    icu.icu_outtime AS outtime,
    icu.los_icu,
    icu.hospital_expire_flag,
    icu.hospstay_seq,
    icu.icustay_seq
FROM `{DERIVED}.icustay_detail` icu
WHERE icu.admission_age >= 18       -- adults only
  AND icu.los_icu >= 0.25           -- ICU stay >= 6 hours
  AND icu.icustay_seq = 1           -- first ICU stay per hospitalization
""", "Base cohort (adults, first ICU stay, >=6h)")

print(f"\nCohort: {len(cohort)} ICU stays")
print(f"  Age: {cohort['age'].mean():.1f} ± {cohort['age'].std():.1f}")
print(f"  Female: {(cohort['gender']=='F').mean()*100:.1f}%")
print(f"  Mortality: {cohort['hospital_expire_flag'].mean()*100:.1f}%")

sepsis3 = run_query(f"""
SELECT
    s.subject_id,
    s.stay_id,
    s.sepsis3,                       -- boolean: meets Sepsis-3?
    s.sofa_time AS sepsis_onset_time -- time of SOFA >= 2 increase
FROM `{DERIVED}.sepsis3` s
WHERE s.stay_id IN (SELECT stay_id FROM `{DERIVED}.icustay_detail`
                    WHERE  los_icu >= 0.25
                      AND icustay_seq = 1)
""", "Sepsis-3 labels")

# Merge into cohort
cohort = cohort.merge(
    sepsis3[['stay_id', 'sepsis3', 'sepsis_onset_time']],
    on='stay_id', how='left'
)
cohort['has_sepsis'] = cohort['sepsis3'].fillna(False).astype(int)

# Compute hours from ICU admission to sepsis onset
cohort['hours_to_sepsis'] = np.where(
    cohort['has_sepsis'] == 1,
    (pd.to_datetime(cohort['sepsis_onset_time']) - pd.to_datetime(cohort['intime'])).dt.total_seconds() / 3600,
    np.nan
)

print(f"\nSepsis cases: {cohort['has_sepsis'].sum()} ({cohort['has_sepsis'].mean()*100:.1f}%)")
print(f"Non-sepsis:   {(cohort['has_sepsis']==0).sum()}")

# For onset prediction, exclude sepsis cases with onset < 6h (not enough prediction window)
early = (cohort['has_sepsis']==1) & (cohort['hours_to_sepsis'] < 6)
print(f"Sepsis onset < 6h (will exclude): {early.sum()}")
cohort = cohort[~early].copy()

print(f"\nFinal cohort: {len(cohort)} stays")
print(f"  Sepsis: {cohort['has_sepsis'].sum()}")
print(f"  Non-sepsis: {(cohort['has_sepsis']==0).sum()}")

stay_ids_str = ','.join(cohort['stay_id'].astype(str).tolist())

vitals = run_query(f"""
SELECT
    stay_id,
    charttime,
    heart_rate,
    sbp, dbp, mbp,
    resp_rate,
    spo2,
    temperature AS temp_c,
    temperature_site
FROM `{DERIVED}.vitalsign`
WHERE stay_id IN ({stay_ids_str})
""", "Vital signs")

gcs = run_query(f"""
SELECT
    stay_id,
    charttime,
    gcs AS gcs_total,
    gcs_motor,
    gcs_verbal,
    gcs_eyes AS gcs_eye
FROM `{DERIVED}.gcs`
WHERE stay_id IN ({stay_ids_str})
""", "GCS scores")

chemistry = run_query(f"""
SELECT
    c.subject_id, c.hadm_id, c.charttime,
    c.sodium, c.potassium, c.chloride, c.bicarbonate,
    c.bun, c.creatinine, c.glucose, c.calcium, c.albumin
FROM `{DERIVED}.chemistry` c
WHERE c.hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                    WHERE stay_id IN ({stay_ids_str}))
""", "Chemistry labs")

# Complete blood count
cbc = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    hemoglobin, hematocrit, wbc, platelet, rbc, mch, mchc, mcv, rdw
FROM `{DERIVED}.complete_blood_count`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "CBC labs")

# Coagulation
coag = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    inr, pt, ptt
FROM `{DERIVED}.coagulation`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "Coagulation labs")

# Blood gas
bg = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    po2, pco2, ph, lactate, baseexcess AS base_excess,
    fio2, so2 AS spo2_bg,
    aado2
FROM `{DERIVED}.bg`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "Blood gas")

enzyme = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    alt, ast, alp, bilirubin_total AS bilirubin, ld_ldh AS ldh
FROM `{DERIVED}.enzyme`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "Enzyme labs")

# Blood differential (bands, neutrophils, lymphocytes)
diff = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    bands, lymphocytes, neutrophils
FROM `{DERIVED}.blood_differential`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "Blood differential")

# Inflammation (CRP, procalcitonin if available)
inflammation = run_query(f"""
SELECT
    subject_id, hadm_id, charttime,
    crp
FROM `{DERIVED}.inflammation`
WHERE hadm_id IN (SELECT hadm_id FROM `{DERIVED}.icustay_detail`
                  WHERE stay_id IN ({stay_ids_str}))
""", "Inflammation markers")

sofa = run_query(f"""
SELECT
    stay_id,
    hr,
    starttime,
    endtime,
    respiration AS sofa_resp,
    coagulation AS sofa_coag,
    liver AS sofa_liver,
    cardiovascular AS sofa_cardio,
    cns AS sofa_cns,
    renal AS sofa_renal,
    sofa_24hours AS sofa_total
FROM `{DERIVED}.sofa`
WHERE stay_id IN ({stay_ids_str})
""", "Hourly SOFA scores")


uo = run_query(f"""
SELECT
    stay_id,
    charttime,
    uo_mlkghr_6hr AS uo_rate_6h,
    urineoutput_6hr AS urineoutput
FROM `{DERIVED}.urine_output_rate`
WHERE stay_id IN ({stay_ids_str})
""", "Urine output rate")

cohort   = pd.read_parquet(f'{DATA_DIR}/cohort.parquet')
unit_map = pd.read_parquet(f'{DATA_DIR}/icu_unit_map.parquet')
cohort   = cohort.merge(unit_map, on='stay_id', how='left')

# ── Use FIRST 5 units only (drop TSICU) ───────────────────────
TARGET_UNITS = [
    'Medical Intensive Care Unit (MICU)',
    'Medical/Surgical Intensive Care Unit (MICU/SICU)',
    'Cardiac Vascular Intensive Care Unit (CVICU)',
    'Surgical Intensive Care Unit (SICU)',
    'Coronary Care Unit (CCU)',
]
UNIT_SHORT = {
    'Medical Intensive Care Unit (MICU)'                       : 'MICU',
    'Medical/Surgical Intensive Care Unit (MICU/SICU)'         : 'MICU/SICU',
    'Cardiac Vascular Intensive Care Unit (CVICU)'             : 'CVICU',
    'Surgical Intensive Care Unit (SICU)'                      : 'SICU',
    'Coronary Care Unit (CCU)'                                 : 'CCU',
}

cohort_5 = cohort[cohort['first_careunit'].isin(TARGET_UNITS)].copy()
cohort_5['unit_short'] = cohort_5['first_careunit'].map(UNIT_SHORT)

print(f"Full cohort  : {len(cohort):,}")
print(f"5-unit cohort: {len(cohort_5):,}")
print("\nPer unit:")
for u in TARGET_UNITS:
    sub = cohort_5[cohort_5['first_careunit'] == u]
    print(f"  {UNIT_SHORT[u]:12s}: {len(sub):6,} stays | "
          f"sepsis {sub['has_sepsis'].sum():5,} ({sub['has_sepsis'].mean()*100:.1f}%)")
    
    
with open(f'{DATA_DIR}/feature_list.json') as f:
    feat_info = json.load(f)
FEATURES        = feat_info['temporal_features']
STATIC_FEATURES = feat_info['static_features']
print(f"Temporal features: {len(FEATURES)} | Static: {len(STATIC_FEATURES)}")

print("Loading NB1 parquet files...")
vitals  = pd.read_parquet(f'{DATA_DIR}/vitals.parquet')
gcs_df  = pd.read_parquet(f'{DATA_DIR}/gcs.parquet')
sofa_df = pd.read_parquet(f'{DATA_DIR}/sofa.parquet')
uo_df   = pd.read_parquet(f'{DATA_DIR}/uo.parquet')
lab_names = ['chemistry','cbc','coag','bg','enzyme','diff','inflammation']
lab_dfs = {n: pd.read_parquet(f'{DATA_DIR}/lab_{n}.parquet')
           for n in lab_names if os.path.exists(f'{DATA_DIR}/lab_{n}.parquet')}
print("All files loaded.")

for df in [vitals, gcs_df, uo_df]:
    df['charttime'] = pd.to_datetime(df['charttime'])
sofa_df['starttime'] = pd.to_datetime(sofa_df['starttime'])
for df in lab_dfs.values():
    df['charttime'] = pd.to_datetime(df['charttime'])
cohort_5['intime']  = pd.to_datetime(cohort_5['intime'])
cohort_5['outtime'] = pd.to_datetime(cohort_5['outtime'])

stay_intime   = cohort_5.set_index('stay_id')['intime'].to_dict()
stay_ids_set  = set(cohort_5['stay_id'].values)

def assign_hour_offset(df, time_col='charttime', id_col='stay_id'):
    df = df[df[id_col].isin(stay_ids_set)].copy()
    df['intime'] = df[id_col].map(stay_intime)
    df['hour']   = ((df[time_col] - df['intime']).dt.total_seconds() / 3600).round().astype(int)
    return df[(df['hour'] >= 0) & (df['hour'] <= 168)].drop(columns=['intime'])

VITAL_FEATURES = [f for f in ['heart_rate','sbp','dbp','mbp','resp_rate','spo2','temp_c'] if f in FEATURES]
GCS_FEATURES   = [f for f in ['gcs_total'] if f in FEATURES]
SOFA_FEATURES  = [f for f in ['sofa_total'] if f in FEATURES]
UO_FEATURES    = [f for f in ['uo_rate_6h','urineoutput'] if f in FEATURES]

vitals_h = assign_hour_offset(vitals)
v_hourly = vitals_h.groupby(['stay_id','hour'])[[c for c in VITAL_FEATURES if c in vitals_h.columns]].mean()
gcs_h    = assign_hour_offset(gcs_df)
g_hourly = gcs_h.groupby(['stay_id','hour'])[[c for c in GCS_FEATURES if c in gcs_h.columns]].mean()
sofa_sub = sofa_df[sofa_df['stay_id'].isin(stay_ids_set)].copy().rename(columns={'hr':'hour'})
sofa_sub = sofa_sub[(sofa_sub['hour']>=0)&(sofa_sub['hour']<=168)]
s_hourly = sofa_sub.groupby(['stay_id','hour'])[[c for c in SOFA_FEATURES if c in sofa_sub.columns]].mean()
uo_h     = assign_hour_offset(uo_df)
u_hourly = uo_h.groupby(['stay_id','hour'])[[c for c in UO_FEATURES if c in uo_h.columns]].mean()

lab_hourly_parts = []
for name, df in lab_dfs.items():
    df_h = assign_hour_offset(df)
    feat_cols = [c for c in FEATURES if c in df_h.columns]
    if feat_cols:
        lab_hourly_parts.append(df_h.groupby(['stay_id','hour'])[feat_cols].mean())

del vitals, gcs_df, sofa_df, uo_df, lab_dfs, vitals_h, gcs_h, sofa_sub, uo_h
print("Building hour grid...")

hour_grids = []
for _, row in cohort_5.iterrows():
    max_h = min(int(row['los_icu'] * 24), 168)
    if max_h < 6: continue
    hour_grids.append(pd.DataFrame({'stay_id': row['stay_id'], 'hour': range(max_h+1)}))

hourly_all = pd.concat(hour_grids, ignore_index=True).set_index(['stay_id','hour'])
for part in [v_hourly, g_hourly, s_hourly, u_hourly] + lab_hourly_parts:
    new_cols = [c for c in part.columns if c not in hourly_all.columns]
    if new_cols:
        hourly_all = hourly_all.join(part[new_cols], how='left')
hourly_all = hourly_all.reset_index()
if 'heart_rate' in hourly_all.columns and 'sbp' in hourly_all.columns:
    hourly_all['shock_index'] = hourly_all['heart_rate'] / hourly_all['sbp'].replace(0, np.nan)
for col in FEATURES:
    if col not in hourly_all.columns:
        hourly_all[col] = np.nan

del v_hourly, g_hourly, s_hourly, u_hourly, lab_hourly_parts
print(f"Hourly data: {len(hourly_all):,} rows, {hourly_all['stay_id'].nunique():,} stays")

print("Imputing...")
hourly_all = hourly_all.sort_values(['stay_id','hour']).reset_index(drop=True)
stay_col   = hourly_all['stay_id']
filled     = hourly_all[FEATURES].groupby(stay_col).transform(lambda x: x.ffill(limit=6).bfill(limit=2))
hourly_all[FEATURES] = filled
del filled
imputer = SimpleImputer(strategy='median')
hourly_all[FEATURES] = imputer.fit_transform(hourly_all[FEATURES])
print(f"  Remaining NaN: {hourly_all[FEATURES].isna().sum().sum()}")

OBS_WINDOW         = 6
T                  = 6
SLIDE_STEP_SEPSIS  = 1
SLIDE_STEP_CONTROL = 3

sepsis_onset_map = cohort_5.set_index('stay_id')['hours_to_sepsis'].to_dict()
has_sepsis_map   = cohort_5.set_index('stay_id')['has_sepsis'].to_dict()

print(f"Building sliding windows (T={T}h)...")
n_features = len(FEATURES)
all_X, all_y, all_sids = [], [], []

for count, (sid, group) in enumerate(hourly_all.groupby('stay_id')):
    if (count+1) % 2000 == 0: print(f"  {count+1}...")
    group    = group.sort_values('hour')
    hours    = group['hour'].values
    features = group[FEATURES].values
    max_hour = int(hours.max())
    has_sep  = has_sepsis_map.get(sid, 0)
    onset_h  = sepsis_onset_map.get(sid, 9999)
    if pd.isna(onset_h): onset_h = 9999
    onset_h   = int(onset_h)
    slide_step = SLIDE_STEP_SEPSIS if has_sep else SLIDE_STEP_CONTROL
    dense = np.full((max_hour+1, n_features), np.nan)
    for h, feat in zip(hours, features):
        if 0 <= int(h) <= max_hour: dense[int(h)] = feat
    for t in range(OBS_WINDOW, max_hour+1, slide_step):
        window = dense[t-OBS_WINDOW:t]
        if len(window) != OBS_WINDOW or np.isnan(window).all(): continue
        if has_sep and t > onset_h: continue
        label = int(t <= onset_h <= t+T) if has_sep else 0
        all_X.append(window); all_y.append(label); all_sids.append(sid)

X_all   = np.array(all_X,   dtype=np.float32)
y_all   = np.array(all_y,   dtype=np.int64)
sids_all = np.array(all_sids)
del all_X, all_y, all_sids, hourly_all
print(f"Total samples: {len(X_all):,} | positive: {y_all.sum():,} ({y_all.mean()*100:.2f}%)")

cohort_5['gender_numeric'] = (cohort_5['gender'] == 'M').astype(int)
static_map  = cohort_5.set_index('stay_id')[STATIC_FEATURES].to_dict('index')
static_all  = np.array([
    [static_map[s][f] for f in STATIC_FEATURES] if s in static_map else [0]*len(STATIC_FEATURES)
    for s in sids_all
], dtype=np.float32)

unit_map_dict = cohort_5.set_index('stay_id')['unit_short'].to_dict()
units_all     = np.array([unit_map_dict.get(s, 'UNK') for s in sids_all])

print("Samples per unit:")
for u in sorted(set(units_all)):
    mask = units_all == u
    print(f"  {u:12s}: {mask.sum():7,} samples | pos {y_all[mask].mean()*100:.2f}%")
    
    
np.random.seed(42)
unit_names = sorted(set(units_all) - {'UNK'})
print(f"5 ICU units: {unit_names}")

unit_data = {}
for unit in unit_names:
    unit_mask   = units_all == unit
    unit_sids   = np.unique(sids_all[unit_mask])
    unit_labels = np.array([has_sepsis_map.get(s,0) for s in unit_sids])
    tr_stays, tmp_stays = train_test_split(unit_sids, test_size=0.3, random_state=42, stratify=unit_labels)
    tmp_labels = np.array([has_sepsis_map.get(s,0) for s in tmp_stays])
    va_stays, te_stays  = train_test_split(tmp_stays, test_size=0.5, random_state=42, stratify=tmp_labels)
    tr_mask = np.isin(sids_all, tr_stays) & unit_mask
    va_mask = np.isin(sids_all, va_stays) & unit_mask
    te_mask = np.isin(sids_all, te_stays) & unit_mask
    unit_data[unit] = {
        'train_idx': np.where(tr_mask)[0],
        'val_idx'  : np.where(va_mask)[0],
        'test_idx' : np.where(te_mask)[0],
    }
    print(f"{unit:12s} | train {tr_mask.sum():6,} | val {va_mask.sum():5,} | test {te_mask.sum():5,} "
          f"| pos% {y_all[tr_mask].mean()*100:.1f}")

global_test_idx = np.concatenate([ud['test_idx'] for ud in unit_data.values()])
all_train_idx   = np.concatenate([ud['train_idx'] for ud in unit_data.values()])
print(f"\nGlobal test: {len(global_test_idx):,} | pos {y_all[global_test_idx].mean()*100:.2f}%")

n_steps, n_feat = X_all.shape[1], X_all.shape[2]
scaler = StandardScaler()
scaler.fit(X_all[all_train_idx].reshape(-1, n_feat))
X_norm = scaler.transform(X_all.reshape(-1, n_feat)).reshape(-1, n_steps, n_feat).astype(np.float32)
X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)

static_scaler = StandardScaler()
static_scaler.fit(static_all[all_train_idx])
static_norm = static_scaler.transform(static_all).astype(np.float32)

del X_all, static_all
print(f"X_norm: {X_norm.shape} | static_norm: {static_norm.shape}")

# ---------------- Hyperparameters ----------------
BATCH_SIZE = 256
LR = 1e-3
FL_ROUNDS = 3
LOCAL_EPOCHS = 3
PATIENCE = 8

# ---------------- Model + Dataset ----------------
class SepsisDataset(Dataset):
    def __init__(self, X, S, y):
        self.X = torch.FloatTensor(X)
        self.S = torch.FloatTensor(S)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.S[i], self.y[i]

class SepsisGRU(nn.Module):
    def __init__(self, n_temp, n_static, hidden=64, n_layers=2, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_temp, hidden), nn.ReLU(), nn.Dropout(dropout*0.5))
        self.gru = nn.GRU(hidden, hidden, n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0, bidirectional=True)
        g = hidden * 2
        self.attn = nn.Sequential(nn.Linear(g, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.clf = nn.Sequential(
            nn.Linear(g + n_static, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden//2, 1))
    def forward(self, x, s):
        h = self.proj(x)
        out, _ = self.gru(h)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = (out * w).sum(dim=1)
        return self.clf(torch.cat([ctx, s], dim=1)).squeeze(-1)

def make_model():
    return SepsisGRU(n_feat, len(STATIC_FEATURES), hidden=64).to(device)

def get_loader(indices, shuffle=True):
    ds = SepsisDataset(X_norm[indices], static_norm[indices], y_all[indices])
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=True)

_tmp_model = make_model()
N_PARAMS = sum(p.numel() for p in _tmp_model.parameters())
print(f"Model parameters: {N_PARAMS:,}")
del _tmp_model

# ---------------- Training + Evaluation ----------------
def train_local(model, loader, epochs, lr=LR, pos_weight=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pw = torch.tensor([pos_weight]).to(device) if pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    model.train()
    losses = []
    for ep in range(epochs):
        for xb, sb, yb in loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb, sb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
    return np.mean(losses)

def evaluate(model, loader, y_true):
    model.eval()
    logits = []
    with torch.no_grad():
        for xb, sb, _ in loader:
            logits.append(model(xb.to(device), sb.to(device)).cpu().numpy())
    probs = 1 / (1 + np.exp(-np.concatenate(logits)))
    
    if len(np.unique(y_true)) < 2:
        return {'auroc': 0.5, 'auprc': 0.0}
        
    auroc = roc_auc_score(y_true, probs)
    auprc = average_precision_score(y_true, probs)
    
    return {'auroc': auroc, 'auprc': auprc}
# ---------------- Energy Model + FedAvg Aggregation (shared) ----------------
CLIENT_COSTS = {unit: c for unit, c in zip(unit_names, [1.0, 1.5, 2.0, 1.2, 1.8])}
ENERGY_MULTIPLIER = 2.0

def compute_energy(unit, bits_sent):
    """Energy proportional to bits × per-unit cost weight (FL-CATE consistent)."""
    return CLIENT_COSTS[unit] * ENERGY_MULTIPLIER * bits_sent

def fedavg_aggregate(global_model, client_sds, client_sizes):
    total = sum(client_sizes)
    gsd = global_model.state_dict()
    for key in gsd:
        gsd[key] = sum(sd[key].float() * (n / total)
                       for sd, n in zip(client_sds, client_sizes)).to(gsd[key].dtype)
    global_model.load_state_dict(gsd)

def save_result(result, name):
    save_dict = {k: v for k, v in result.items() if k != 'best_state_dict'}
    with open(f'{OUTPUT_DIR}/{name}.pkl', 'wb') as f:
        pickle.dump(save_dict, f)
    import shutil
    drive_results = f'{DRIVE_OUT}/fl5_exp_results'
    os.makedirs(drive_results, exist_ok=True)
    shutil.copy(f'{OUTPUT_DIR}/{name}.pkl', f'{drive_results}/{name}.pkl')
    print(f"  Saved {name}.pkl to Drive")

# Container that ALL algorithm cells write into.
# Visualization reads from this dict, so any subset of methods is OK.
if 'all_results' not in globals():
    all_results = {}

print("Setup complete. all_results dict initialized.")
print(f"Client costs: {CLIENT_COSTS}")

# ---------------- Generic FL loop (with periodic checkpointing) ----------------
def run_fl_generic(compress_fn, desc, fl_rounds=FL_ROUNDS,
                   local_epochs=LOCAL_EPOCHS, patience=10**9,
                   checkpoint_name=None,
                   checkpoint_after=50,
                   checkpoint_every=5):
    """
    Generic FL loop with periodic full-result checkpoints.

    compress_fn(local_sd, global_sd, unit) -> (send_sd, bits_sent)

    Checkpointing
    -------------
    If `checkpoint_name` is given, every `checkpoint_every` rounds after
    round `checkpoint_after`, save a COMPLETE result dict (with fresh test
    eval) to Drive. Each checkpoint pkl is a usable standalone result —
    no recovery hacks needed, just load it into all_results directly.

    Manual interrupt (Colab stop button) is also caught: a final
    checkpoint is saved before the function returns.
    """
    print(f"\n{'='*60}\n  {desc}\n{'='*60}")

    global_model = make_model()
    history = {
        'round': [], 'train_loss': [],
        'val_auroc': [], 'val_auprc': [], 'val_acc': [],
        'bits_this_round': [], 'cum_bits': [],
        'energy_this_round': [], 'cum_energy': [],
    }
    best_auroc = 0; best_state = None; no_improve = 0
    cum_bits = 0; cum_energy = 0

    all_val_idx = np.concatenate([ud['val_idx'] for ud in unit_data.values()])
    val_loader = get_loader(all_val_idx, shuffle=False)
    test_loader = get_loader(global_test_idx, shuffle=False)
    y_test = y_all[global_test_idx]

    ckpt_dir = f'{DRIVE_OUT}/fl5_exp_results'
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = (f'{ckpt_dir}/checkpoint_{checkpoint_name}.pkl'
                 if checkpoint_name else None)

    def _evaluate_and_save(rnd):
        """Evaluate best_state on test set and save complete result dict.
        After this returns, the pkl on disk is a usable standalone result."""
        if ckpt_path is None or best_state is None:
            return None
        eval_model = make_model()
        eval_model.load_state_dict(best_state)
        test_res = evaluate(eval_model, test_loader, y_test)
        del eval_model

        full_result = {
            'desc': desc,
            'history': history,
            'test_auroc': test_res['auroc'],
            'test_auprc': test_res['auprc'],
            'test_accuracy': test_res['accuracy'],
            'total_bits': cum_bits,
            'total_energy': cum_energy,
            'rounds_completed': rnd,
            'best_state_dict': {k: v.cpu().numpy().tolist()
                                for k, v in best_state.items()},
        }
        with open(ckpt_path, 'wb') as f:
            pickle.dump(full_result, f)
        return test_res

    try:
        for rnd in range(fl_rounds):
            client_sds, client_sizes, client_bits, client_energy = [], [], [], []
            round_losses = []
            global_sd = global_model.state_dict()

            for unit in unit_names:
                local_model = make_model()
                local_model.load_state_dict(copy.deepcopy(global_sd))
                loader = get_loader(unit_data[unit]['train_idx'])
                y_u = y_all[unit_data[unit]['train_idx']]
                pw = (1 - y_u.mean()) / max(y_u.mean(), 1e-6)
                loss = train_local(local_model, loader, local_epochs, pos_weight=pw)
                round_losses.append(loss)

                local_sd = local_model.state_dict()
                send_sd, bits_sent = compress_fn(local_sd, global_sd, unit)
                energy = compute_energy(unit, bits_sent)

                client_sds.append(send_sd)
                client_sizes.append(len(unit_data[unit]['train_idx']))
                client_bits.append(bits_sent)
                client_energy.append(energy)

            fedavg_aggregate(global_model, client_sds, client_sizes)
            res = evaluate(global_model, val_loader, y_all[all_val_idx])

            round_bits = sum(client_bits) * 2
            round_energy = sum(client_energy) * 2
            cum_bits += round_bits
            cum_energy += round_energy

            history['round'].append(rnd + 1)
            history['train_loss'].append(np.mean(round_losses))
            history['val_auroc'].append(res['auroc'])
            history['val_auprc'].append(res['auprc'])
            history['val_acc'].append(res['accuracy'])
            history['bits_this_round'].append(round_bits)
            history['cum_bits'].append(cum_bits)
            history['energy_this_round'].append(round_energy)
            history['cum_energy'].append(cum_energy)

            print(f"  R{rnd+1:2d} | Loss {np.mean(round_losses):.4f} | "
                  f"AUROC {res['auroc']:.4f} | AUPRC {res['auprc']:.4f} | "
                  f"Acc {res['accuracy']:.4f} | Bits {round_bits/1e6:.2f}M | "
                  f"Energy {round_energy/1e6:.2f}M")

            if res['auroc'] > best_auroc:
                best_auroc = res['auroc']
                best_state = copy.deepcopy(global_model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            # ---- Periodic checkpoint with full test eval ----
            if (rnd + 1) > checkpoint_after and (rnd + 1) % checkpoint_every == 0:
                test_res = _evaluate_and_save(rnd + 1)
                if test_res:
                    print(f"        ✓ Checkpoint @ R{rnd+1} | "
                          f"TEST AUROC {test_res['auroc']:.4f} | "
                          f"AUPRC {test_res['auprc']:.4f}")

            if no_improve >= patience:
                print(f"  Early stopping at round {rnd+1}")
                break

    except KeyboardInterrupt:
        rnd_done = len(history['round'])
        print(f"\n  ⚠ Interrupted at round {rnd_done}.")
        if best_state is not None:
            test_res = _evaluate_and_save(rnd_done)
            if test_res:
                print(f"  ✓ Final checkpoint with test eval saved | "
                      f"TEST AUROC {test_res['auroc']:.4f} | "
                      f"AUPRC {test_res['auprc']:.4f}")

    # ---- Final save (executes even after interrupt) ----
    if best_state is None:
        print("  ⚠ No model trained, returning None.")
        return None

    final_test = _evaluate_and_save(len(history['round']))
    if final_test:
        print(f"\n  FINAL TEST: AUROC {final_test['auroc']:.4f} | "
              f"AUPRC {final_test['auprc']:.4f} | Acc {final_test['accuracy']:.4f}")
        print(f"  Total cum bits: {cum_bits/1e6:.1f}M | cum energy: {cum_energy/1e6:.1f}M")

    # Read back the just-saved pkl so the return value matches the file
    if ckpt_path:
        with open(ckpt_path, 'rb') as f:
            return pickle.load(f)
    # Fallback when no checkpoint_name was given
    return {
        'desc': desc, 'history': history,
        'test_auroc': final_test['auroc'] if final_test else 0,
        'test_auprc': final_test['auprc'] if final_test else 0,
        'test_accuracy': final_test['accuracy'] if final_test else 0,
        'total_bits': cum_bits, 'total_energy': cum_energy,
    }

print("Generic FL loop ready (with periodic checkpointing).")

# ============================================================
#  FedAvg baseline — no compression
# ============================================================
def compress_fedavg(local_sd, global_sd, unit):
    bits_sent = N_PARAMS * 32  # 32-bit float per param
    return local_sd, bits_sent

res_fedavg = run_fl_generic(compress_fedavg, desc='FedAvg (baseline)')
save_result(res_fedavg, 'exp1_fedavg')
all_results['FedAvg'] = res_fedavg


# ============================================================
#  FedAvg + 8-bit Quantization
# ============================================================
QUANT_BITS = 8   # change here to try other bit-widths

def quantize_state_dict(state_dict, bits=8):
    """Per-tensor min-max quantization. Returns dequantized weights."""
    q = OrderedDict()
    for k, v in state_dict.items():
        vf = v.float()
        vmin, vmax = vf.min(), vf.max()
        if vmax - vmin < 1e-8:
            q[k] = vf.clone()
            continue
        levels = 2 ** bits - 1
        norm = (vf - vmin) / (vmax - vmin)
        qt = torch.round(norm * levels)
        dq = (qt / levels) * (vmax - vmin) + vmin
        q[k] = dq.to(v.dtype)
    return q

def bits_quantized(state_dict, bits):
    n_params = sum(v.numel() for v in state_dict.values())
    n_tensors = len(state_dict)
    return n_params * bits + n_tensors * 64  # 2 floats (min,max) overhead per tensor

def compress_quant(local_sd, global_sd, unit):
    send_sd = quantize_state_dict(local_sd, bits=QUANT_BITS)
    bits_sent = bits_quantized(local_sd, QUANT_BITS)
    return send_sd, bits_sent

res_quant = run_fl_generic(compress_quant, desc=f'FedAvg + {QUANT_BITS}-bit Quantization')
save_result(res_quant, f'exp2_quant{QUANT_BITS}')
all_results[f'FedAvg+Q{QUANT_BITS}'] = res_quant

# ============================================================
#  FedAvg + Top-K% Sparsification (on the delta = local - global)
# ============================================================
TOPK_PCT = 10   # keep top 10% of delta entries by magnitude

def topk_sparsify_delta(local_sd, global_sd, k_percent):
    deltas = OrderedDict()
    for k in local_sd:
        deltas[k] = local_sd[k].float() - global_sd[k].float()
    flat_delta = torch.cat([v.flatten() for v in deltas.values()])
    total_params = flat_delta.numel()
    abs_flat = flat_delta.abs()
    n_keep = max(1, int(total_params * k_percent / 100))
    if n_keep >= total_params:
        return local_sd, total_params
    _, top_idx = torch.topk(abs_flat, n_keep)
    mask_flat = torch.zeros_like(flat_delta)
    mask_flat[top_idx] = 1.0
    sp_state = OrderedDict()
    offset = 0
    for key, val in local_sd.items():
        numel = val.numel()
        layer_mask = mask_flat[offset:offset+numel].reshape(val.shape)
        layer_delta = deltas[key] * layer_mask
        sp_state[key] = (global_sd[key].float() + layer_delta).to(val.dtype)
        offset += numel
    return sp_state, n_keep

def bits_topk(n_sent_values, bits_per_value=32, bits_per_index=32):
    return n_sent_values * (bits_per_value + bits_per_index)

def compress_topk(local_sd, global_sd, unit):
    send_sd, n_sent = topk_sparsify_delta(local_sd, global_sd, k_percent=TOPK_PCT)
    bits_sent = bits_topk(n_sent)
    return send_sd, bits_sent

res_topk = run_fl_generic(compress_topk, desc=f'FedAvg + Top-{TOPK_PCT}% Sparsification')
save_result(res_topk, f'exp3_topk{TOPK_PCT}')
all_results[f'FedAvg+TopK{TOPK_PCT}'] = res_topk

# ============================================================
#  Algorithm 6: FL-CATE  (Vaishnav et al., IEEE IoT-J 2025)
#  ----------------------------------------------------------
#  Communication-Adaptive Sparsification with Error Compensation.
#  Strict implementation of Algorithm 1 in the paper:
#    https://doi.org/10.1109/JIOT.2024.3490855
#
#  Two implementation choices worth flagging
#  -----------------------------------------
#  (A) Vectorized B selection.  The paper writes
#         B_i^k = argmax_{B in {1..d}} Efficiency_B(Δ + e),
#      Efficiency(B) = ||S_B(x)||² / (C1·(B·log2(d) + FPP) + C0).
#      With |x|² sorted descending, the numerator of Efficiency(B)
#      for every B is just torch.cumsum(sorted_sq). The denominator
#      is an affine function of B. So we can compute Efficiency(B)
#      for ALL B in {1..d} in a single vectorized expression and
#      take argmax — no loop, no candidate sampling, no
#      approximation. This realizes the paper's exact optimum and
#      is what the paper means by "submodular ⇒ solved quickly
#      under linear cost".
#
#  (B) Cost model.  We follow the paper's affine model
#      PayLoad(B) = B · log2(d) + FPP  (bits)
#      Cost(B)    = C1 · PayLoad(B) + C0  (bits)
#      with C0 = 100 bits/transmission as a small but realistic
#      setup overhead. Per-client C1 = CLIENT_COSTS[unit] keeps
#      the cost-aware behavior (different ICU paths cost differently).
# ============================================================

CATE_FPP            = 32     # floating-point precision per kept value
CATE_SETUP_BITS_C0  = 100.0  # affine setup overhead per transmission

# Per-client error buffers (persist across rounds; reset on cell re-run)
_cate_err = {u: None for u in unit_names}


def _cate_choose_B(x_flat, d, c1):
    """
    Find B* = argmax_{B=1..d}  Information(B) / Cost(B), vectorized.

        Information(B) = ||S_B(x)||² / ||x||²              (paper Eq. 3)
        Cost(B)        = c1 · (B·log2(d) + FPP) + C0       (paper §IV-A)

    Returns (B_star, info_at_Bstar) — info reported for logging only.
    """
    abs_sq = x_flat ** 2
    total_sq = abs_sq.sum()
    if total_sq.item() < 1e-12:
        return 1, 0.0

    # Descending sort of squared magnitudes; cumsum gives ||S_B||² for B=1..d.
    sorted_sq, _ = torch.sort(abs_sq, descending=True)
    cumsum_sq = torch.cumsum(sorted_sq, dim=0)              # shape (d,)
    info_all = cumsum_sq / total_sq                         # Information(B) for B=1..d

    # Affine cost for each B
    log2_d = math.log2(max(d, 2))
    B_arange = torch.arange(1, d + 1, device=x_flat.device, dtype=torch.float32)
    cost_all = c1 * (B_arange * log2_d + CATE_FPP) + CATE_SETUP_BITS_C0   # shape (d,)

    eff_all = info_all / cost_all
    B_star = int(torch.argmax(eff_all).item()) + 1          # +1: index 0 ↔ B=1
    return B_star, info_all[B_star - 1].item()


def _cate_payload_bits(B, d):
    """Raw bits-on-the-wire for a given B. Matches the cost-formula
    structure (without the c1 weighting, which is a per-client cost
    factor, not extra bits)."""
    log2_d = math.log2(max(d, 2))
    return B * (log2_d + CATE_FPP) + CATE_SETUP_BITS_C0


def compress_fl_cate(local_sd, global_sd, unit):
    """FL-CATE compress_fn (Algorithm 1, lines 8–11 of the paper).

    For client i in round k:
      1. Δ_i^k    = local - global                      (caller computes)
      2. x        = Δ_i^k + e_i^k                       (error compensation)
      3. B_i^k    = argmax_B Efficiency_B(x)            (vectorized)
      4. S_B(x)   = top-B of x by magnitude             (sparsification)
      5. send_sd  = global + S_B(x)                     (line 10 reconstruction)
      6. e_i^{k+1}= x - S_B(x)                          (line 11)
    """
    # 1) Layer-wise Δ, then flatten
    deltas = OrderedDict()
    for k in local_sd:
        deltas[k] = local_sd[k].float() - global_sd[k].float()
    flat_delta = torch.cat([v.flatten() for v in deltas.values()])
    d = flat_delta.numel()

    # 2) Add persistent error buffer
    e_prev = _cate_err[unit]
    if e_prev is None or e_prev.numel() != d:
        e_prev = torch.zeros_like(flat_delta)
    x = flat_delta + e_prev

    # 3) Vectorized argmax over B
    B, _ = _cate_choose_B(x, d, c1=CLIENT_COSTS[unit])

    # 4) Top-B sparsification of x (Δ + e), NOT just Δ
    _, top_idx = torch.topk(x.abs(), B)
    s_B = torch.zeros_like(x)
    s_B[top_idx] = x[top_idx]

    # 6) Update error buffer
    _cate_err[unit] = (x - s_B).detach()

    # 5) Rebuild send_sd layer by layer
    send_sd = OrderedDict()
    offset = 0
    for key, val in local_sd.items():
        n = val.numel()
        layer_update = s_B[offset:offset + n].reshape(val.shape)
        send_sd[key] = (global_sd[key].float() + layer_update).to(val.dtype)
        offset += n

    bits_sent = int(_cate_payload_bits(B, d))
    return send_sd, bits_sent


# Reset error buffers (so re-running this cell is reproducible)
_cate_err = {u: None for u in unit_names}

res_fl_cate = run_fl_generic(
    compress_fl_cate,
    desc='FL-CATE (Vaishnav 2025): communication-adaptive sparsification + EC',
    fl_rounds=50)
save_result(res_fl_cate, 'exp6_fl_cate50round')
all_results['FL-CATE'] = res_fl_cate

# ============================================================
#  Algorithm 7: FL-CATE + Quantization
#  ----------------------------------------------------------
#  Composition: FL-CATE selects an adaptive B with full
#  error compensation, then we quantize the kept values to
#  CATEQ_BITS bits using stochastic uniform quantization
#  (QSGD-style). This stacks two compression mechanisms:
#    (1) FL-CATE's adaptive sparsification + EC      -- already in cell 6
#    (2) per-tensor uniform quantization on kept vals -- added here
#
#  Key implementation detail: error compensation must account
#  for BOTH compression errors. We update the buffer using the
#  *quantized & dequantized* values, so the EC mechanism can
#  recover from quantization noise too — not just sparsification.
#
#  Cost accounting:
#    payload(B) = B * (log2(d) + bits) + 32  + C0
#                  ^^^^^^^^^^^^^^^^^^   ^^^   ^^^
#                  index + quant value  norm  setup
# ============================================================

CATEQ_BITS         = 8     # quantization bit-width for kept values
CATEQ_FPP_QUANT    = CATEQ_BITS
CATEQ_SETUP_BITS   = CATE_SETUP_BITS_C0  # reuse FL-CATE's C0

# Per-client error buffers, persistent across rounds
_cateq_err = {u: None for u in unit_names}


def _stoch_quantize(vals, bits):
    """QSGD-style stochastic quantization. Returns dequantized values
    so we can directly use them in send_sd reconstruction."""
    if vals.numel() == 0:
        return vals
    norm = vals.norm(p=2)
    if norm.item() < 1e-12:
        return torch.zeros_like(vals)
    n_levels = 2 ** bits - 1
    sign = torch.sign(vals)
    scaled = (vals.abs() / norm) * n_levels
    l_floor = scaled.floor()
    prob = scaled - l_floor
    rand = torch.rand_like(prob)
    levels = l_floor + (rand < prob).float()
    # Dequantize: receiver reconstructs as sign * level/n_levels * norm
    return sign * (levels / n_levels) * norm


def _cateq_payload_bits(B, d, bits):
    """Bits sent: B indices (log2(d) each) + B quantized values
    (`bits` each) + 1 norm scalar (32 bits) + C0 setup."""
    log2_d = math.log2(max(d, 2))
    return B * (log2_d + bits) + 32 + CATEQ_SETUP_BITS


def _cateq_choose_B(x_flat, d, c1, bits):
    """Same vectorized argmax as FL-CATE, but cost reflects quantization."""
    abs_sq = x_flat ** 2
    total_sq = abs_sq.sum()
    if total_sq.item() < 1e-12:
        return 1

    sorted_sq, _ = torch.sort(abs_sq, descending=True)
    cumsum_sq = torch.cumsum(sorted_sq, dim=0)
    info_all = cumsum_sq / total_sq

    log2_d = math.log2(max(d, 2))
    B_arange = torch.arange(1, d + 1, device=x_flat.device, dtype=torch.float32)
    cost_all = c1 * (B_arange * (log2_d + bits) + 32 + CATEQ_SETUP_BITS)

    eff_all = info_all / cost_all
    return int(torch.argmax(eff_all).item()) + 1


def compress_fl_cate_quant(local_sd, global_sd, unit):
    """FL-CATE + Quantization compress_fn.

    Per client per round:
      1. Δ = local - global
      2. x = Δ + e   (error compensation)
      3. B* = argmax_B Eff_B(x) under quant-aware cost
      4. s_B = top-B of x by magnitude (sparsify)
      5. s_B_q = stoch_quantize(s_B values, CATEQ_BITS) (quantize)
      6. send_sd = global + s_B_q
      7. e_new = x - s_B_q   (EC absorbs BOTH sparsification AND
                              quantization error)
    """
    # Step 1
    deltas = OrderedDict()
    for k in local_sd:
        deltas[k] = local_sd[k].float() - global_sd[k].float()
    flat_delta = torch.cat([v.flatten() for v in deltas.values()])
    d = flat_delta.numel()

    # Step 2: add error buffer
    e_prev = _cateq_err[unit]
    if e_prev is None or e_prev.numel() != d:
        e_prev = torch.zeros_like(flat_delta)
    x = flat_delta + e_prev

    # Step 3: choose B (quant-aware cost)
    B = _cateq_choose_B(x, d,
                        c1=CLIENT_COSTS[unit],
                        bits=CATEQ_BITS)

    # Step 4: top-B sparsify
    _, top_idx = torch.topk(x.abs(), B)
    kept_vals = x[top_idx]

    # Step 5: quantize kept values
    kept_vals_q = _stoch_quantize(kept_vals, CATEQ_BITS)

    # Reconstruct sparse + quantized update vector
    s_B_q = torch.zeros_like(x)
    s_B_q[top_idx] = kept_vals_q

    # Step 7: EC absorbs both sparsification AND quantization noise
    _cateq_err[unit] = (x - s_B_q).detach()

    # Step 6: rebuild send_sd by layers
    send_sd = OrderedDict()
    offset = 0
    for key, val in local_sd.items():
        n = val.numel()
        layer_update = s_B_q[offset:offset + n].reshape(val.shape)
        send_sd[key] = (global_sd[key].float() + layer_update).to(val.dtype)
        offset += n

    bits_sent = int(_cateq_payload_bits(B, d, CATEQ_BITS))
    return send_sd, bits_sent


# Reset error buffers
_cateq_err = {u: None for u in unit_names}

res_fl_cateq = run_fl_generic(
    compress_fl_cate_quant,
    desc=f'FL-CATE + {CATEQ_BITS}-bit Quantization',
    fl_rounds=50)   # match FL-CATE's round budget for fair comparison
save_result(res_fl_cateq, f'exp7_fl_cate_q{CATEQ_BITS}')
all_results[f'FL-CATE+Q{CATEQ_BITS}'] = res_fl_cateq


import os
import pickle

all_results = {}# ============================================================
#  Visualization Configuration — edit this cell to control plots
# ============================================================
# Set to None → plot every method present in `all_results`.
# Set to a list → plot only those, in that exact order.
METHODS_TO_PLOT = METHODS_TO_PLOT = ['FedAvg', 'FedAvg+Q8', 'FedAvg+TopK10', 'FL-CATE', 'FL-CATE+Q8']
# e.g. METHODS_TO_PLOT = ['FedAvg', 'FedAvg+CAT', 'FedAvg+CAT+Q8']

# If True, load any *.pkl results sitting in OUTPUT_DIR / Drive into all_results.
# Useful if you ran some experiments in a previous session.
LOAD_FROM_DISK = True

# Color palette — extend if you add new methods
COLORS = {
    # Baseline (no compression) — neutral gray, visually recedes
    'FedAvg':         '#888888',

    # Static compression baselines — warm tones (orange family)
    'FedAvg+Q8':      '#ff7f0e',  # 橙
    'FedAvg+TopK10':  '#d62728',  # 红

    # Hybrid (low-rank + sparse) — earthy tone
    'FL-CATE':    '#8c564b',  # 棕

    # FL-CATE family — cool tones (blue/teal family) for visual grouping
    'FL-CATE+Q8':        '#1f77b4',  # 深蓝

    # Fallback list — if you add new methods later, they'll pull from here
    '_extra': ['#9467bd', '#2ca02c', '#e377c2', '#bcbd22', '#7f7f7f'],
}

# Map saved-pickle filenames -> method keys (so loading from disk works)
DISK_FILE_TO_KEY = {
    'exp1_fedavg.pkl':    'FedAvg',
    'exp2_quant8.pkl':    'FedAvg+Q8',
    'exp3_topk10.pkl':    'FedAvg+TopK10',
    'exp6_fl_cate50round.pkl':'FL-CATE',
    'exp7_fl_cate_q8.pkl':'FL-CATE+Q8'
}

if LOAD_FROM_DISK:
    drive_results = f'{DRIVE_OUT}/fl5_exp_results'
    for src_dir in [OUTPUT_DIR, drive_results]:
        if not os.path.isdir(src_dir): continue
        for fname, key in DISK_FILE_TO_KEY.items():
            fpath = os.path.join(src_dir, fname)
            if os.path.exists(fpath) and key not in all_results:
                with open(fpath, 'rb') as f:
                    all_results[key] = pickle.load(f)
                print(f"  Loaded {key} from {fpath}")

# Resolve which methods to plot
if METHODS_TO_PLOT is None:

    methods = list(all_results.keys())

else:

    methods = [m for m in METHODS_TO_PLOT if m in all_results]

    missing = [m for m in METHODS_TO_PLOT if m not in all_results]

    if missing:
        print(f"Warning: missing methods: {missing}")

if not methods:
    raise RuntimeError("No methods to plot.")

print(f"Plotting {len(methods)} method(s): {methods}")
# Assign colors (use defined ones first, then fallbacks)
def color_for(name, idx):
    if name in COLORS: return COLORS[name]
    return COLORS['_extra'][idx % len(COLORS['_extra'])]

print(f"Plotting {len(methods)} method(s): {methods}")

# ============================================================
# Summary Table
# ============================================================

print("\n" + "="*75)

print(f"  {'Method':<20} {'AUROC':>8} {'AUPRC':>8} "
      f"{'Bits (M)':>10} {'Energy (M)':>12}")

print("-"*75)

for name in methods:

    r = all_results[name]

    print(f"  {name:<20} "
          f"{r['test_auroc']:>8.4f} "
          f"{r['test_auprc']:>8.4f} "
          f"{r['total_bits']/1e6:>10.1f} "
          f"{r['total_energy']/1e6:>12.1f}")

print("="*75)

import os
import pickle

all_results = {}# ============================================================
#  Visualization Configuration — edit this cell to control plots
# ============================================================
# Set to None → plot every method present in `all_results`.
# Set to a list → plot only those, in that exact order.
METHODS_TO_PLOT = METHODS_TO_PLOT = ['FedAvg', 'FedAvg+Q8', 'FedAvg+TopK10', 'FL-CATE', 'FL-CATE+Q8']
# e.g. METHODS_TO_PLOT = ['FedAvg', 'FedAvg+CAT', 'FedAvg+CAT+Q8']

# If True, load any *.pkl results sitting in OUTPUT_DIR / Drive into all_results.
# Useful if you ran some experiments in a previous session.
LOAD_FROM_DISK = True

# Color palette — extend if you add new methods
COLORS = {
    # Baseline (no compression) — neutral gray, visually recedes
    'FedAvg':         '#888888',

    # Static compression baselines — warm tones (orange family)
    'FedAvg+Q8':      '#ff7f0e',  # 橙
    'FedAvg+TopK10':  '#d62728',  # 红

    # Hybrid (low-rank + sparse) — earthy tone
    'FL-CATE':    '#8c564b',  # 棕

    # FL-CATE family — cool tones (blue/teal family) for visual grouping
    'FL-CATE+Q8':        '#1f77b4',  # 深蓝

    # Fallback list — if you add new methods later, they'll pull from here
    '_extra': ['#9467bd', '#2ca02c', '#e377c2', '#bcbd22', '#7f7f7f'],
}

# Map saved-pickle filenames -> method keys (so loading from disk works)
DISK_FILE_TO_KEY = {
    'exp1_fedavg.pkl':    'FedAvg',
    'exp2_quant8.pkl':    'FedAvg+Q8',
    'exp3_topk10.pkl':    'FedAvg+TopK10',
    'exp6_fl_cate50round.pkl':'FL-CATE',
    'exp7_fl_cate_q8.pkl':'FL-CATE+Q8'
}

if LOAD_FROM_DISK:
    drive_results = f'{DRIVE_OUT}/fl5_exp_results'
    for src_dir in [OUTPUT_DIR, drive_results]:
        if not os.path.isdir(src_dir): continue
        for fname, key in DISK_FILE_TO_KEY.items():
            fpath = os.path.join(src_dir, fname)
            if os.path.exists(fpath) and key not in all_results:
                with open(fpath, 'rb') as f:
                    all_results[key] = pickle.load(f)
                print(f"  Loaded {key} from {fpath}")

# Resolve which methods to plot
if METHODS_TO_PLOT is None:

    methods = list(all_results.keys())

else:

    methods = [m for m in METHODS_TO_PLOT if m in all_results]

    missing = [m for m in METHODS_TO_PLOT if m not in all_results]

    if missing:
        print(f"Warning: missing methods: {missing}")

if not methods:
    raise RuntimeError("No methods to plot.")

print(f"Plotting {len(methods)} method(s): {methods}")
# Assign colors (use defined ones first, then fallbacks)
def color_for(name, idx):
    if name in COLORS: return COLORS[name]
    return COLORS['_extra'][idx % len(COLORS['_extra'])]

print(f"Plotting {len(methods)} method(s): {methods}")

# ============================================================
#  Secondary: AUPRC vs Energy + Loss vs Iterations
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for j, name in enumerate(methods):
    h = all_results[name]['history']
    ax.plot(np.array(h['cum_energy'])/1e6, h['val_auprc'],
            label=name, color=color_for(name, j), linewidth=2)
ax.set_xlabel('Cumulative Energy (M units)')
ax.set_ylabel('Val AUPRC')
ax.set_title('AUPRC vs Energy')
ax.set_xscale('log')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
for j, name in enumerate(methods):
    h = all_results[name]['history']
    ax.plot(h['round'], h['train_loss'],
            label=name, color=color_for(name, j), linewidth=2)
ax.set_xlabel('Round'); ax.set_ylabel('Train Loss')
ax.set_title('Loss vs Iterations')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/auprc_energy.png', dpi=150, bbox_inches='tight')
plt.show()
