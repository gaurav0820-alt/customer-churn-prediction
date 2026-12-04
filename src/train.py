"""
Customer Churn Prediction - training pipeline
---------------------------------------------
Predicts which telecom customers are likely to cancel their subscription,
so a retention team can contact them before they leave.

Dataset: IBM Telco Customer Churn (7,043 customers, 21 columns)
Run:     python src/train.py
"""
from pathlib import Path
import json
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, classification_report,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco_churn.csv"
OUT = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset to {DATA} ...")
        urllib.request.urlretrieve(URL, DATA)
    return pd.read_csv(DATA)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges is blank for brand-new customers (tenure 0) -> they have paid nothing yet
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    # Feature engineering
    df["AvgChargePerMonth"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"],
                                       df["MonthlyCharges"])
    service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["NumServices"] = (df[service_cols] == "Yes").sum(axis=1)
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                               labels=["0-1y", "1-2y", "2-4y", "4-6y"]).astype(str)
    return df.drop(columns=["customerID"])


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def main():
    OUT.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = clean(load_data())
    print(f"Rows: {len(df):,} | churn rate: {df.Churn.mean():.1%}")

    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                                        max_depth=3, random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = float(scores.mean())
        print(f"{name:22s} CV ROC-AUC = {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(cv_scores, key=cv_scores.get)
    best = Pipeline([("prep", build_preprocessor(X_train)), ("model", candidates[best_name])])
    # Pick the probability threshold that maximises F1 using out-of-fold predictions on the
    # training set only, so the test set stays untouched until final evaluation.
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    threshold = float(thr[np.argmax(f1s)])

    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    auc = roc_auc_score(y_test, proba)
    f1 = f1_score(y_test, pred)
    report = classification_report(y_test, pred, output_dict=True)
    print(f"\nBest model: {best_name} | test ROC-AUC {auc:.3f} | F1 {f1:.3f} @ threshold {threshold:.2f}")
    print(classification_report(y_test, pred, target_names=["Stays", "Churns"]))

    # Simple business view: contact the top 20% riskiest customers
    top = pd.DataFrame({"p": proba, "y": y_test.values}).sort_values("p", ascending=False)
    k = int(len(top) * 0.2)
    captured = top.head(k)["y"].sum() / top["y"].sum()
    print(f"Contacting the riskiest 20% of customers reaches {captured:.0%} of all churners.")

    # Plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax[0], name=best_name)
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].set_title("ROC curve (test set)")
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stays", "Churns"],
                                            ax=ax[1], cmap="Blues", colorbar=False)
    ax[1].set_title(f"Confusion matrix @ {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(OUT / "roc_confusion.png", dpi=130)

    # Feature importance via permutation-free route: model-native importances / coefficients
    feat_names = best.named_steps["prep"].get_feature_names_out()
    mdl = best.named_steps["model"]
    imp = mdl.feature_importances_ if hasattr(mdl, "feature_importances_") else np.abs(mdl.coef_[0])
    fi = (pd.Series(imp, index=[f.split("__", 1)[1] for f in feat_names])
          .sort_values(ascending=False).head(12))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fi[::-1].plot.barh(ax=ax, color="#2563eb")
    ax.set_title("Top churn drivers")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=130)

    metrics = {
        "best_model": best_name,
        "cv_roc_auc": cv_scores,
        "test_roc_auc": round(auc, 4),
        "test_f1_churn": round(f1, 4),
        "threshold": round(threshold, 3),
        "recall_churn": round(report["1"]["recall"], 4),
        "precision_churn": round(report["1"]["precision"], 4),
        "churners_captured_in_top20pct": round(float(captured), 4),
        "top_drivers": fi.index[:5].tolist(),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"pipeline": best, "threshold": threshold}, MODEL_DIR / "churn_model.joblib")
    print(f"Saved model to {MODEL_DIR/'churn_model.joblib'} and results to {OUT}")


if __name__ == "__main__":
    main()
