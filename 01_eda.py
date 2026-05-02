import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from config import (DATA_FILE, SHEET_NAME, COL_RENAME, TARGET,
                    FEATURES, FEATURE_LABELS, FIG_DIR, TAB_DIR)

def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
    df.rename(columns=COL_RENAME, inplace=True)
    df.drop(columns=["id"], errors="ignore", inplace=True)

    num_cols = ["edad", "grado", "total_tdm", "espo_acv",
                "celu_acv", "delta_acv", "imc", "paq_a", "sueno"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["dolor"] = df["dolor"].astype(int)
    df["sexo"]  = df["sexo"].astype(int)

    print(f"Dataset cargado: {df.shape[0]} filas × {df.shape[1]} columnas")
    print(f"Nulos por columna:\n{df.isnull().sum()}\n")
    return df

def descriptivos_por_grupo(df: pd.DataFrame) -> pd.DataFrame:
    """Replica Tabla 1 del documento de referencia."""
    rows = []
    continuas = ["edad", "imc", "paq_a", "sueno", "celu_acv", "espo_acv", "total_tdm"]

    for col in continuas:
        total   = f"{df[col].mean():.2f} ({df[col].std():.2f})"
        con     = df.loc[df[TARGET]==1, col]
        sin     = df.loc[df[TARGET]==0, col]
        con_str = f"{con.mean():.2f} ({con.std():.2f})"
        sin_str = f"{sin.mean():.2f} ({sin.std():.2f})"
        _, p = stats.ttest_ind(con.dropna(), sin.dropna())
        rows.append({
            "Variable": FEATURE_LABELS.get(col, col),
            "Total (n=303)": total,
            "Con dolor (n=40)": con_str,
            "Sin dolor (n=123)": sin_str,
            "p-valor": f"{'**' if p<0.05 else ''}{p:.3f}{'**' if p<0.05 else ''}",
        })

    fem_total = (df["sexo"]==1).sum()
    fem_con   = ((df["sexo"]==1) & (df[TARGET]==1)).sum()
    fem_sin   = ((df["sexo"]==1) & (df[TARGET]==0)).sum()
    ct = pd.crosstab(df["sexo"], df[TARGET])
    _, p_sex, _, _ = stats.chi2_contingency(ct)
    rows.append({
        "Variable": "Sexo femenino n [%]",
        "Total (n=303)": f"{fem_total} [{fem_total/len(df)*100:.1f}]",
        "Con dolor (n=40)": f"{fem_con} [{fem_con/df[TARGET].sum()*100:.1f}]",
        "Sin dolor (n=123)": f"{fem_sin} [{fem_sin/(df[TARGET]==0).sum()*100:.1f}]",
        "p-valor": f"{'**' if p_sex<0.05 else ''}{p_sex:.3f}{'**' if p_sex<0.05 else ''}",
    })

    tabla = pd.DataFrame(rows)
    print("\n=== TABLA 1: Características de la población ===")
    print(tabla.to_string(index=False))
    tabla.to_csv(TAB_DIR / "tabla1_descriptivos.csv", index=False)
    print(f"\nGuardado: {TAB_DIR}/tabla1_descriptivos.csv")
    return tabla

def plot_distribucion_target(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Distribución de Dolor Cervical en Adolescentes", fontsize=13, weight="bold")

    counts = df[TARGET].value_counts()
    labels = ["Sin dolor", "Con dolor"]
    colors = ["#3B82F6", "#EF4444"]

    axes[0].pie(counts, labels=labels, colors=colors, autopct="%1.1f%%",
                startangle=90, textprops={"fontsize": 11})
    axes[0].set_title("Proporción")

    bars = axes[1].bar(labels, counts, color=colors, edgecolor="white", width=0.5)
    for bar, count in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     str(count), ha="center", va="bottom", fontsize=11, weight="bold")
    axes[1].set_ylabel("n participantes")
    axes[1].set_title("Frecuencia absoluta")
    axes[1].set_ylim(0, counts.max() * 1.15)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = FIG_DIR / "fig0_distribucion_target.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada: {path}")

def plot_boxplots(df: pd.DataFrame):
    continuas = ["edad", "imc", "paq_a", "sueno", "celu_acv", "espo_acv", "total_tdm"]
    n = len(continuas)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    colors = ["#3B82F6", "#EF4444"]

    for i, col in enumerate(continuas):
        data_groups = [df.loc[df[TARGET]==0, col].dropna(),
                       df.loc[df[TARGET]==1, col].dropna()]
        bp = axes[i].boxplot(data_groups, patch_artist=True,
                             medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        axes[i].set_xticklabels(["Sin dolor", "Con dolor"])
        axes[i].set_title(FEATURE_LABELS.get(col, col), fontsize=10, weight="bold")
        axes[i].spines[["top", "right"]].set_visible(False)

    axes[-1].set_visible(False)
    fig.suptitle("Distribución de variables por presencia de dolor cervical",
                 fontsize=13, weight="bold", y=1.01)
    plt.tight_layout()
    path = FIG_DIR / "fig1_boxplots_por_grupo.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada: {path}")

def plot_correlacion(df: pd.DataFrame):
    cols = ["dolor"] + FEATURES
    corr = df[cols].corr()
    labels = ["Dolor"] + [FEATURE_LABELS.get(c, c) for c in FEATURES]

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, ax=ax,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("Matriz de correlación de variables", fontsize=13, weight="bold", pad=15)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    path = FIG_DIR / "fig2_correlacion.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada: {path}")

if __name__ == "__main__":
    print("=" * 60)
    print("  EDA — Dolor de Cuello en Adolescentes")
    print("=" * 60)

    df = load_data()

    print(f"\nDesbalance de clases:")
    vc = df[TARGET].value_counts()
    print(f"  Sin dolor (0): {vc[0]} ({vc[0]/len(df)*100:.1f}%)")
    print(f"  Con dolor (1): {vc[1]} ({vc[1]/len(df)*100:.1f}%)")

    tabla1 = descriptivos_por_grupo(df)
    plot_distribucion_target(df)
    plot_boxplots(df)
    plot_correlacion(df)

    print("\nEDA completado. Archivos en outputs/")
