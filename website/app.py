from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from catboost import CatBoostClassifier, Pool
import pandas as pd

app = FastAPI()

# Allow requests from your GitHub Pages domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

bst = CatBoostClassifier()
bst.load_model("outputs/catboost_v1.cbm")

cats = ["C_MNTH", "C_HOUR", "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF",
        "V_TYPE", "P_SEX", "P_PSN", "P_SAFE"]

class CrashInput(BaseModel):
    C_MNTH: str
    C_HOUR: str
    C_RCFG: str
    C_WTHR: str
    C_RSUR: str
    C_RALN: str
    C_TRAF: str
    V_TYPE: str
    P_SEX: str
    P_PSN: str
    P_SAFE: str
    V_YEAR: float
    P_AGE: float

@app.post("/predict")
def predict(payload: CrashInput):
    row = payload.dict()
    new_data = pd.DataFrame([row])

    for c in cats:
        new_data[c] = new_data[c].astype(str).fillna("__MISSING__")

    new_data["V_YEAR"] = pd.to_numeric(new_data["V_YEAR"], errors="coerce").fillna(-1)
    new_data["P_AGE"] = pd.to_numeric(new_data["P_AGE"], errors="coerce").fillna(-1)

    pool = Pool(new_data, cat_features=cats)
    proba = bst.predict_proba(pool)
    p_fatal = float(proba[0, 2])

    return {"p_fatal": p_fatal}
