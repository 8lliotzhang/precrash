from catboost import CatBoostClassifier, Pool
import pandas as pd

bst = CatBoostClassifier()
bst.load_model("outputs/catboost_v1.cbm")

cats = ["C_MNTH", "C_HOUR", "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF",
        "V_TYPE", "P_SEX", "P_PSN", "P_SAFE"]

# Build one row as a dictionary → DataFrame
row = {
    "C_MNTH": "12",
    "C_HOUR": "17",
    "C_RCFG": "4",
    "C_WTHR": "6",
    "C_RSUR": "5",
    "C_RALN": "4",
    "C_TRAF": "18",
    "V_TYPE": "1",
    "P_SEX":  "M",
    "P_PSN":  "11",
    "P_SAFE": "1",
    "V_YEAR": 2017,
    "P_AGE":  85
}

new_data = pd.DataFrame([row])

# Clean categoricals
for c in cats:
    new_data[c] = new_data[c].astype(str).fillna("__MISSING__")

# Clean numerics
new_data["V_YEAR"] = pd.to_numeric(new_data["V_YEAR"], errors="coerce").fillna(-1)
new_data["P_AGE"]  = pd.to_numeric(new_data["P_AGE"],  errors="coerce").fillna(-1)

# Predict
pool = Pool(new_data, cat_features=cats)
proba = bst.predict_proba(pool)
p_fatal = float(proba[0, 2])

print("P(fatality) =", round(p_fatal, 5))