# train_classifier.py
import os
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

base_path = "./features-to-efficacy"
output_path = os.path.join(base_path, "output_all_features")
os.makedirs(output_path, exist_ok=True)

file_paths = [os.path.join("mappings", f"tally_merged_{k}.csv") for k in [50, 60, 70, 80, 90, 100]]
df_all = pd.concat([pd.read_csv(f) for f in file_paths], ignore_index=True)
df_all["label"] = df_all["TCR"].apply(lambda x: 2 if "**" in x else (1 if "*" in x else 0))

feature_cols = [
    "TCRα_p_Contact",
    "MHCα_p_Contact",
    "TCRα_p_Correlation",
    "TCRβ_p_Correlation",
    "MHCα_p_Correlation",
    "MHCβ_p_Correlation",
    "TCRα_p_Hbond",
    "TCRα_MHC_Hbond",
]

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", XGBClassifier(
        objective="multi:softprob",
        learning_rate=0.052,
        n_estimators=717,
        max_depth=2,
        subsample=1,
        colsample_bytree=0.93,
        min_child_weight=1,
        gamma=0,
        reg_alpha=0,
        reg_lambda=7.84,
        random_state=42,
        eval_metric="mlogloss"
    ))
])

pipeline.fit(df_all[feature_cols], df_all["label"])
joblib.dump(pipeline, os.path.join(output_path, "classifier.joblib"))
joblib.dump(pipeline.named_steps["scaler"], os.path.join(output_path, "scaler.joblib"))