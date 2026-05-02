import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics         import (roc_auc_score, accuracy_score,
                                     recall_score, precision_score,
                                     f1_score, confusion_matrix,
                                     roc_curve)
from sklearn.inspection      import permutation_importance
from xgboost                 import XGBClassifier
from scipy                   import stats

from config import (DATA_FILE, SHEET_NAME, COL_RENAME, TARGET, FEATURES,
                    FEATURE_LABELS, RANDOM_STATE, TEST_SIZE, CV_FOLDS,
                    OUT_DIR, TAB_DIR)

def load_clean_data():
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    df.rename(columns=COL_RENAME, inplace=True)
    df.drop(columns=["id"], errors="ignore", inplace=True)
    num_cols = ["edad", "grado", "total_tdm", "espo_acv",
                "celu_acv", "delta_acv", "imc", "paq_a", "sueno"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dolor"] = df["dolor"].astype(int)
    df["sexo"]  = df["sexo"].astype(int)
    df.dropna(subset=FEATURES + [TARGET], inplace=True)
    return df

def build_models():
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE,
                                      class_weight="balanced", solver="lbfgs")),
    ])

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )

    xgb = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=3,
        use_label_encoder=False, eval_metric="logloss",
        random_state=RANDOM_STATE, verbosity=0,
    )

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    SVC(kernel="rbf", probability=True,
                       class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    return {
        "Regresión Logística": lr,
        "Random Forest":       rf,
        "XGBoost":             xgb,
        "SVM":                 svm,
    }

def calcular_metricas(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "AUC":          round(roc_auc_score(y_true, y_prob), 4),
        "Accuracy":     round(accuracy_score(y_true, y_pred), 4),
        "Sensibilidad": round(recall_score(y_true, y_pred), 4),
        "Especificidad":round(tn / (tn + fp), 4),
        "Precisión":    round(precision_score(y_true, y_pred, zero_division=0), 4),
        "F1-Score":     round(f1_score(y_true, y_pred), 4),
    }

def or_logistic(model, X_train, y_train):
    """Retorna DataFrame con OR, CI_lower, CI_upper, p-valor."""
    clf = model.named_steps["clf"]
    scaler = model.named_steps["scaler"]
    X_sc = scaler.transform(X_train)

    coef  = clf.coef_[0]
    inter = clf.intercept_[0]

    probs = clf.predict_proba(X_sc)[:, 1]
    W     = np.diag(probs * (1 - probs))
    Xb    = np.hstack([X_sc, np.ones((X_sc.shape[0], 1))])
    try:
        cov   = np.linalg.inv(Xb.T @ W @ Xb)
        se    = np.sqrt(np.diag(cov)[:-1])
    except np.linalg.LinAlgError:
        se = np.full(len(coef), np.nan)

    z     = coef / se
    p_val = 2 * (1 - stats.norm.cdf(np.abs(z)))
    or_   = np.exp(coef)
    ci_lo = np.exp(coef - 1.96 * se)
    ci_hi = np.exp(coef + 1.96 * se)

    rows = []
    for feat, o, lo, hi, p in zip(FEATURES, or_, ci_lo, ci_hi, p_val):
        rows.append({
            "Variable":  FEATURE_LABELS.get(feat, feat),
            "OR":        f"{o:.2f}",
            "IC 95%":    f"({lo:.2f} – {hi:.2f})",
            "p-valor":   f"{'**' if p<0.05 else ''}{p:.3f}{'**' if p<0.05 else ''}",
        })
    return pd.DataFrame(rows)

def importancia_vars(model, model_name, X_train, metric="mean_decrease_impurity"):
    if model_name == "Random Forest":
        imp = model.feature_importances_
    elif model_name == "XGBoost":
        imp = model.feature_importances_
    else:
        return None

    df = pd.DataFrame({
        "Variable":    [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "Importancia": [round(v, 4) for v in imp],
    }).sort_values("Importancia", ascending=False).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    return df[["Rank", "Variable", "Importancia"]]

def perm_importance_svm(model, X_test, y_test):
    r = permutation_importance(model, X_test, y_test,
                               n_repeats=30, random_state=RANDOM_STATE,
                               scoring="roc_auc")
    df = pd.DataFrame({
        "Variable":    [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "Importancia": [round(v, 4) for v in r.importances_mean],
        "DE":          [round(v, 4) for v in r.importances_std],
    }).sort_values("Importancia", ascending=False).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    return df[["Rank", "Variable", "Importancia", "DE"]]

def save_roc_data(results: dict):
    roc_data = {}
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
        roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                          "auc": res["metricas"]["AUC"]}
    import json
    path = OUT_DIR / "roc_data.json"
    with open(path, "w") as f:
        json.dump(roc_data, f)
    print(f"Datos ROC guardados: {path}")

def run():
    print("=" * 60)
    print("  MODELOS — Dolor de Cuello en Adolescentes")
    print("=" * 60)

    df = load_clean_data()
    X  = df[FEATURES].values
    y  = df[TARGET].values

    print(f"\nDataset final: {X.shape[0]} muestras, {X.shape[1]} features")
    print(f"Clases — Sin dolor: {(y==0).sum()} | Con dolor: {(y==1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    models  = build_models()
    cv      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    metricas_rows = []

    for name, model in models.items():
        print(f"\n  Entrenando: {name} ...")
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        cv_str = f"{cv_auc.mean():.4f} ± {cv_auc.std():.4f}"

        met = calcular_metricas(y_test, y_pred, y_prob)
        met["AUC CV (media ± DE)"] = cv_str

        results[name] = {
            "model":    model,
            "y_test":   y_test,
            "y_prob":   y_prob,
            "y_pred":   y_pred,
            "metricas": met,
        }

        row = {"Modelo": name}
        row.update(met)
        metricas_rows.append(row)

        print(f"    AUC test={met['AUC']:.4f} | AUC CV={cv_str} | F1={met['F1-Score']:.4f}")

    tabla_comp = pd.DataFrame(metricas_rows)
    tabla_comp.to_csv(TAB_DIR / "tabla_comparativa_modelos.csv", index=False)
    print(f"\nTabla comparativa: {TAB_DIR}/tabla_comparativa_modelos.csv")
    print(tabla_comp.to_string(index=False))

    asociacion = {}
    for name, res in results.items():
        model = res["model"]
        if name == "Regresión Logística":
            df_imp = or_logistic(model, X_train, y_train)
        elif name in ("Random Forest", "XGBoost"):
            df_imp = importancia_vars(model, name, X_train)
        else:
            df_imp = perm_importance_svm(model, X_test, y_test)

        asociacion[name] = df_imp
        path = TAB_DIR / f"asociacion_{name.replace(' ', '_').lower()}.csv"
        df_imp.to_csv(path, index=False)
        print(f"Asociación {name}: {path}")

    save_roc_data(results)

    joblib.dump(results, OUT_DIR / "results.pkl")
    print(f"\nModelos y resultados guardados en outputs/results.pkl")

    return results, asociacion

if __name__ == "__main__":
    run()
