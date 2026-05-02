import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from config import (OUT_DIR, FIG_DIR, TAB_DIR, MODEL_COLORS, FEATURES,
                    FEATURE_LABELS, TARGET)

plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
})

def plot_roc_curves():
    with open(OUT_DIR / "roc_data.json") as f:
        roc_data = json.load(f)

    fig, ax = plt.subplots(figsize=(7, 6))

    for name, data in roc_data.items():
        color = MODEL_COLORS.get(name, "#666")
        ax.plot(data["fpr"], data["tpr"], color=color, lw=2.5,
                label=f"{name}  (AUC = {data['auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Azar (AUC = 0.500)")

    ax.axhline(y=0, xmin=0, xmax=0, color="none")
    ax.annotate("Modelo R (referencia)\nAUC = 0.760",
                xy=(0.62, 0.58), fontsize=8, color="#6B7280",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB", alpha=0.8))

    ax.set_xlabel("1 - Especificidad (Tasa de Falsos Positivos)")
    ax.set_ylabel("Sensibilidad (Tasa de Verdaderos Positivos)")
    ax.set_title("Curvas ROC — Comparación de Modelos\nDolor Cervical en Adolescentes",
                 weight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    path = FIG_DIR / "fig3_roc_curves.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Curvas ROC: {path}")

def plot_confusion_matrices(results: dict):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    fig.suptitle("Matrices de Confusión por Modelo (conjunto de prueba)",
                 fontsize=12, weight="bold", y=1.02)

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(res["y_test"], res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Sin dolor", "Con dolor"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=10, weight="bold", pad=8)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real" if list(results.keys()).index(name) == 0 else "")

    plt.tight_layout()
    path = FIG_DIR / "fig4_confusion_matrices.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Matrices de confusión: {path}")

def plot_feature_importance():
    model_files = {
        "Random Forest": TAB_DIR / "asociacion_random_forest.csv",
        "XGBoost":       TAB_DIR / "asociacion_xgboost.csv",
        "SVM":           TAB_DIR / "asociacion_svm.csv",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Importancia de Variables por Modelo",
                 fontsize=12, weight="bold", y=1.01)

    for ax, (name, fpath) in zip(axes, model_files.items()):
        if not fpath.exists():
            ax.set_visible(False)
            continue
        df = pd.read_csv(fpath)
        df = df.sort_values("Importancia")
        color = MODEL_COLORS.get(name, "#6B7280")

        bars = ax.barh(df["Variable"], df["Importancia"],
                       color=color, alpha=0.85, edgecolor="white")
        ax.set_title(name, weight="bold", pad=8)
        ax.set_xlabel("Importancia")
        ax.tick_params(axis="y", labelsize=8)

        for bar, val in zip(bars, df["Importancia"]):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=7.5)

    plt.tight_layout()
    path = FIG_DIR / "fig5_feature_importance.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Importancia de variables: {path}")

def plot_or_forest():
    fpath = TAB_DIR / "asociacion_regresión_logística.csv"
    if not fpath.exists():
        print("  No se encontro archivo de OR para regresion logistica")
        return

    df = pd.read_csv(fpath)

    ors, lo, hi, sig = [], [], [], []
    for _, row in df.iterrows():
        try:
            o = float(row["OR"])
            ci = row["IC 95%"].replace("(", "").replace(")", "").split("–")
            l, h = float(ci[0].strip()), float(ci[1].strip())
            ors.append(o); lo.append(l); hi.append(h)
            sig.append("**" in str(row["p-valor"]))
        except Exception:
            ors.append(1); lo.append(1); hi.append(1); sig.append(False)

    df["OR_f"] = ors
    df["lo"]   = lo
    df["hi"]   = hi
    df["sig"]  = sig

    df = df.sort_values("OR_f")
    colors = ["#EF4444" if s else "#94A3B8" for s in df["sig"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        ax.plot([row["lo"], row["hi"]], [i, i], color=colors[i], lw=2.5)
        ax.scatter(row["OR_f"], i, color=colors[i], s=60, zorder=5)

    ax.axvline(x=1, color="#374151", lw=1.5, linestyle="--", alpha=0.6)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["Variable"], fontsize=9)
    ax.set_xlabel("Odds Ratio (IC 95%)")
    ax.set_title("Forest Plot — Regresión Logística\n(Variables en rojo: p < 0.05)",
                 weight="bold", pad=10)

    patch_sig  = mpatches.Patch(color="#EF4444", label="Significativo (p<0.05)")
    patch_ns   = mpatches.Patch(color="#94A3B8", label="No significativo")
    ax.legend(handles=[patch_sig, patch_ns], fontsize=9, loc="lower right")

    plt.tight_layout()
    path = FIG_DIR / "fig6_or_forest_plot.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Forest plot OR: {path}")

def plot_metrics_comparison():
    fpath = TAB_DIR / "tabla_comparativa_modelos.csv"
    if not fpath.exists():
        return

    df = pd.read_csv(fpath)
    metricas = ["AUC", "Accuracy", "Sensibilidad", "Especificidad", "F1-Score"]
    modelos  = df["Modelo"].tolist()

    x     = np.arange(len(metricas))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[m] for m in metricas]
        bars = ax.bar(x + i * width, vals, width,
                      label=row["Modelo"],
                      color=MODEL_COLORS.get(row["Modelo"], "#999"),
                      alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, weight="bold")

    ax.axhline(y=0.76, color="#6B7280", lw=1.5, linestyle=":",
               label="AUC modelo R (0.76)", alpha=0.8)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metricas, fontsize=10)
    ax.set_ylabel("Valor métrica")
    ax.set_ylim(0, 1.12)
    ax.set_title("Comparación de Métricas entre Modelos",
                 weight="bold", fontsize=12, pad=10)
    ax.legend(fontsize=9, loc="upper left", ncol=2)

    plt.tight_layout()
    path = FIG_DIR / "fig7_metricas_comparacion.png"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Comparacion de metricas: {path}")

if __name__ == "__main__":
    print("=" * 60)
    print("  FIGURAS — Dolor de Cuello en Adolescentes")
    print("=" * 60)

    results_path = OUT_DIR / "results.pkl"
    if not results_path.exists():
        print("Ejecuta primero 02_modelos.py")
        sys.exit(1)

    results = joblib.load(results_path)

    plot_roc_curves()
    plot_confusion_matrices(results)
    plot_feature_importance()
    plot_or_forest()
    plot_metrics_comparison()

    print("\nTodas las figuras generadas en outputs/figuras/")
