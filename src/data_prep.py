"""
data_prep.py — Stage 2: data cleaning, feature engineering, leakage-safe
preprocessing and splitting for the Hospital Readmission pipeline.

Implemented per the capstone brief. End state: a model frame of ~69,973 rows at
~9% positive, and a stratified train/val/test split with the preprocessor fit on
the TRAIN split only (fitting happens in the notebook / src/train.py).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

import config as cfg

# Integer-coded administrative categories — semantically categorical, not numeric.
ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

# Number of most-frequent medical specialties kept before collapsing to 'Other'.
TOP_K_SPECIALTIES = 10


def load_raw():
    """Read cfg.RAW_CSV with na_values=['?'] so '?' becomes NaN; return the DataFrame."""
    return pd.read_csv(cfg.RAW_CSV, na_values=["?"], low_memory=False)


def clean(df):
    """Stage 2.1 — leakage-safe cleaning + target creation.

    1) Keep the FIRST encounter per patient (rows are not independent otherwise;
       duplicate patients across train/test would leak patient identity).
    2) Drop expired/hospice discharges — those patients cannot be readmitted, so
       keeping them would poison the negative class (label validity).
    3) Build the binary target: readmitted == '<30' -> 1, else 0.
    4) Drop identifiers, ~97%-missing weight, administrative payer_code and
       constant / near-constant medication columns (no signal).
    """
    df = df.copy()

    # 1) first encounter per patient — sort by encounter_id so 'first' is chronological
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")

    # 2) remove invalid-label records (expired / hospice)
    df = df[~df["discharge_disposition_id"].isin(cfg.EXPIRED_HOSPICE_DISPOSITIONS)]

    # 3) binary target
    df[cfg.TARGET] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    # 4) drop unusable columns (only those present)
    df = df.drop(columns=[c for c in cfg.DROP_COLS if c in df.columns])

    return df.reset_index(drop=True)


# --- ICD-9 grouping -----------------------------------------------------------
def _icd9_group(code):
    """Map a raw ICD-9 code (string) to a coarse clinical category.

    Standard grouping for this dataset (Strack et al., 2014):
    Circulatory 390–459 + 785, Respiratory 460–519 + 786, Digestive 520–579 + 787,
    Diabetes 250.xx, Injury 800–999, Musculoskeletal 710–739,
    Genitourinary 580–629 + 788, Neoplasms 140–239, everything else 'Other'.
    V/E codes (supplementary/external causes) -> 'Other'; missing -> 'Missing'.
    """
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 390 <= num <= 459 or int(num) == 785:
        return "Circulatory"
    if 460 <= num <= 519 or int(num) == 786:
        return "Respiratory"
    if 520 <= num <= 579 or int(num) == 787:
        return "Digestive"
    if int(num) == 250:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or int(num) == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


_AGE_MIDPOINT = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}


def engineer_features(df):
    """Stage 2.2 — dataset-specific engineered features, each clinically justified.

    * ICD-9 grouping: diag_1/2/3 have ~700+ raw codes; grouping to ~10 clinical
      categories makes them learnable and interpretable.
    * age midpoint: ordinal age bands -> numeric midpoint preserves ordering.
    * service_utilization: total prior outpatient+emergency+inpatient contacts —
      a proxy for overall illness burden / health-system dependence.
    * num_med_changes: count of 'Up'/'Down' across medication columns — therapy
      instability at discharge is a readmission risk signal.
    * medical_specialty top-k: ~70 raw specialties collapsed to the 10 most
      frequent + 'Other' (missing kept as its own 'Missing' level — informative).
    """
    df = df.copy()

    # ICD-9 grouping
    for c in ["diag_1", "diag_2", "diag_3"]:
        if c in df.columns:
            df[c] = df[c].map(_icd9_group)

    # age band -> numeric midpoint
    if "age" in df.columns:
        df["age"] = df["age"].map(_AGE_MIDPOINT)

    # service utilisation
    df["service_utilization"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    # medication-change count across the med columns present
    med_cols = [c for c in cfg.MED_COLS if c in df.columns]
    df["num_med_changes"] = df[med_cols].isin(["Up", "Down"]).sum(axis=1)

    # collapse high-cardinality medical_specialty to top-k + Other; keep Missing
    if "medical_specialty" in df.columns:
        spec = df["medical_specialty"].fillna("Missing")
        top = spec.value_counts().drop(labels=["Missing"], errors="ignore").head(TOP_K_SPECIALTIES).index
        df["medical_specialty"] = spec.where(spec.isin(set(top) | {"Missing"}), "Other")

    # integer-coded admin categories are categorical, not numeric
    for c in ID_CODE_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str)

    return df


def get_feature_lists(df):
    """Return (numeric_cols, categorical_cols), excluding cfg.TARGET."""
    feats = df.drop(columns=[cfg.TARGET], errors="ignore")
    numeric = feats.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in feats.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric, categorical):
    """Stage 2.3 — ONE leakage-safe ColumnTransformer (NOT fit here).

    numeric: median SimpleImputer + StandardScaler
    categorical: constant SimpleImputer + OneHotEncoder(handle_unknown='ignore')
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
    )


def get_model_frame():
    """Full raw -> cleaned -> engineered modelling frame."""
    return engineer_features(clean(load_raw()))


def get_splits(df=None):
    """Stage 2.4 — stratified train/val/test split created BEFORE any fitting.

    test = cfg.TEST_SIZE of all rows; val = cfg.VAL_SIZE of the remaining train.
    Stratified on the target so the ~9% positive rate is preserved in every split.
    The preprocessor is fit on TRAIN only (in the notebook / train.py).
    """
    if df is None:
        df = get_model_frame()
    X = df.drop(columns=[cfg.TARGET])
    y = df[cfg.TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=cfg.VAL_SIZE, stratify=y_train,
        random_state=cfg.RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
