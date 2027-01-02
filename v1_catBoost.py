import numpy as np
import shap
import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    log_loss, accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, average_precision_score, precision_recall_curve
)
from sklearn.model_selection import train_test_split

print("v1 catboost start!")

# CHANGELOG
# removed the soft prob force fatality mechanism
# numeric p_age, v_year
# output the final model
# Shapley analysis (hey did we do this yet)
# NOW with wday!


#categorical vars
cats = ["C_WDAY", "C_MNTH", "C_HOUR", "C_RCFG", "C_WTHR", "C_RSUR", "C_RALN", "C_TRAF", "V_TYPE", "P_SEX", "P_PSN", "P_SAFE"]
dtypes = {c: str for c in cats}
trainset = pd.read_csv('data/v0_train+wday.csv', dtype=dtypes, low_memory=False)

# V_YEAR, P_AGE turned into numerics, so we add them back as numeric
trainset["V_YEAR"] = pd.to_numeric(trainset["V_YEAR"], errors="coerce")
trainset["P_AGE"] = pd.to_numeric(trainset["P_AGE"], errors="coerce")

# split out the answers
X_train = trainset.drop(columns=['P_ISEV'])
y_train = trainset['P_ISEV']          

# create a test set from prev defined eval; split out answers
testset = pd.read_csv('data/v0_eval+wday.csv', dtype=dtypes, low_memory=False)
# add year and age as numerics again
testset["V_YEAR"] = pd.to_numeric(testset["V_YEAR"], errors="coerce")
testset["P_AGE"]  = pd.to_numeric(testset["P_AGE"],  errors="coerce")
X_test = testset.drop(columns=['P_ISEV'])
y_test = testset['P_ISEV']

# fill in NaN values
for frame in (X_train, X_test):
    frame[cats] = frame[cats].fillna('__MISSING__')
    frame["V_YEAR"] = frame["V_YEAR"].fillna(-1)
    frame["P_AGE"]  = frame["P_AGE"].fillna(-1)

# Hold out part of the TRAIN data for early stopping AND threshold tuning,
# so the eval set stays untouched until the final scoring
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=42
)

# specialized CatBoost data input thing
cbtrain = Pool(X_fit, label=y_fit, cat_features=cats)
cbval = Pool(X_val, label=y_val, cat_features=cats)
cbtest = Pool(X_test, label=y_test, cat_features=cats)


# fatality weighing
    # i_sev out: [0 = no injury, 1 = injury, 2 = fatality].
    # Fatalities = rare, so each fatality row counts FATALITY_WEIGHT times as much
    # as a no-injury row during training.... try values between 10 and 50 and compare?
FATALITY_WEIGHT = 20
class_weights = [1, 1, FATALITY_WEIGHT]

bst = CatBoostClassifier(
    loss_function='MultiClass',
    eval_metric='MultiClass',          # multi-class log loss
    learning_rate=0.04,
    iterations=1000,
    early_stopping_rounds=100,         # stop if validation loss hasn't improved for 100 rounds
    class_weights=class_weights,       # upweight the rare fatality class
    random_seed=42,
    verbose=100
)
bst.fit(cbtrain, eval_set=cbval, use_best_model=True)

# Class order CatBoost uses for the probability columns (should be [0, 1, 2])
classes = list(bst.classes_)
fatality_col = classes.index(2)

print(f"Best iteration: {bst.get_best_iteration()}")

# Predictions on the eval set
y_pred_proba = bst.predict_proba(cbtest)
y_pred_class = np.asarray(classes)[np.argmax(y_pred_proba, axis=1)]   # plain argmax
 
p_fatal = pd.Series(y_pred_proba[:, fatality_col], index=y_test.index)


# the average fatality probabilities below are NOT calibrated risk estimates
print("Log Loss:", log_loss(y_test, y_pred_proba, labels=classes))
print("Accuracy:", accuracy_score(y_test, y_pred_class))

print(classification_report(y_test, y_pred_class, zero_division=0))
print(confusion_matrix(y_test, y_pred_class, labels=[0, 1, 2]))


# Average fatality probability by actual class
print(
    p_fatal.groupby(y_test)
    .mean()
    .rename(index={0: "No injury", 1: "Injury", 2: "Fatality"})
)

# Convert multiclass labels into binary fatality labels
y_fatal = (y_test == 2).astype(int)

# ROC-AUC and PR-AUC for fatality 
auc = roc_auc_score(y_fatal, p_fatal)
print(f"Fatality ROC-AUC: {auc:.5f}")
pr_auc = average_precision_score(y_fatal, p_fatal)
print(f"Fatality PR-AUC: {pr_auc:.5f}")
# - huh
print(type(y_pred_proba))
print(y_pred_proba.shape)
print(y_pred_proba[:5])
# - huh

# Fatality probabilities for actual fatality cases 
fatality_probs = p_fatal[y_test == 2].rename("Fatality probability")

print(fatality_probs.describe(
    percentiles=[.10, .25, .50, .75, .90, .95, .99]
))

min_idx = fatality_probs.idxmin()
max_idx = fatality_probs.idxmax()

print("Minimum:")
print("Index:", min_idx)
print("Probability:", fatality_probs.min())

print("\nMaximum:")
print("Index:", max_idx)
print("Probability:", fatality_probs.max())
# remember: in eval_dead, ++2 to the given idx for the matching row: idx starts at 0,  row 1 is header
print("done :3")

import os
os.makedirs('outputs', exist_ok=True)

pd.DataFrame({
    'y_true': y_test.to_numpy(),
    'p_fatal': p_fatal.to_numpy(),
}, index=y_test.index).rename_axis('row').to_csv('outputs/catboost_preds.csv')
pd.Series(bst.get_feature_importance(), index=X_fit.columns, name='importance') \
    .to_csv('outputs/catboost_importance.csv')

# save the model
bst.save_model("outputs/catboost_v1+wday.cbm")

# SHAP analysis

# Smaple X_test
SAMPLE_SIZE = min(5000, len(X_test)) # at most 5000 rows, or fewer if test set is smaller
X_shap = X_test.sample(n=SAMPLE_SIZE, random_state=42) 
cb_shap = Pool(X_shap, cat_features=cats) 

shap_all = bst.get_feature_importance(cb_shap, type='ShapValues')
shap_fatal = shap_all[:, fatality_col, :-1] # slices (0,1) out and keeps 2 (fatality)

# Save mean |SHAP| feature importance
mean_abs_shap = np.abs(shap_fatal).mean(axis=0)
pd.Series(mean_abs_shap, index=X_shap.columns, name="mean_abs_shap") \
    .sort_values(ascending=False) \
    .to_csv("outputs/shap_fatal_importance.csv")

# Plot 1 - Global Feature Importance (positive value = inc in fatality probability, negative value = dec fatality probability)
plt.figure()
shap.summary_plot(shap_fatal, X_shap, plot_type="bar", show=False)
plt.title("SHAP Feature Importance (Fatality Class)")
plt.tight_layout()
plt.savefig("outputs/shap_fatal_bar.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot 2 - Beeswarm Plot [shows which features matter most and how each feature pushes individual pred. up or down] (Beeswarm Simulator on robllox)
plt.figure()
shap.summary_plot(shap_fatal, X_shap, show=False)
plt.title("SHAP Summary Plot (Fatality Class)")
plt.tight_layout()
plt.savefig("outputs/shap_fatal_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved SHAP plots and CSV to outputs/")