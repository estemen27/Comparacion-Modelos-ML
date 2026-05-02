from pathlib import Path

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
OUT_DIR    = BASE_DIR / "outputs"
FIG_DIR    = OUT_DIR  / "figuras"
TAB_DIR    = OUT_DIR  / "tablas"

DATA_FILE  = DATA_DIR / "base_dolor_cuello.xlsx"
SHEET_NAME = "BASE PARA TESIS"

COL_RENAME = {
    "Escriba el código asignado": "id",
    "Sexo":       "sexo",
    "Edad":       "edad",
    "Grado":      "grado",
    "TotalTDM":   "total_tdm",
    "Dolor":      "dolor",
    "Espo-ACV":   "espo_acv",
    "Celu-ACV":   "celu_acv",
    "Delta-ACV":  "delta_acv",
    "IMC":        "imc",
    "PAQ-A":      "paq_a",
    "Sueño":      "sueno",
}

TARGET = "dolor"

FEATURES = ["edad", "sexo", "grado", "imc", "paq_a", "sueno",
            "celu_acv", "espo_acv", "total_tdm"]

FEATURE_LABELS = {
    "edad":      "Edad",
    "sexo":      "Sexo",
    "grado":     "Grado escolar",
    "imc":       "IMC",
    "paq_a":     "Actividad física (PAQ-A)",
    "sueno":     "Alteraciones del sueño",
    "celu_acv":  "Ángulo cervical con celular",
    "espo_acv":  "Ángulo cervical espontáneo",
    "total_tdm": "Dependencia al móvil (TDM)",
}

RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5

MODEL_COLORS = {
    "Regresión Logística": "#2563EB",
    "Random Forest":       "#16A34A",
    "XGBoost":             "#DC2626",
    "SVM":                 "#9333EA",
}

MODEL_JUSTIFICATIONS = {
    "Regresión Logística": (
        "Modelo de referencia estadística clásica; permite estimar OR e IC95% "
        "para cada predictor y replica la metodología del modelo en R, "
        "facilitando la comparación directa."
    ),
    "Random Forest": (
        "Método de ensamble basado en árboles de decisión que captura relaciones "
        "no lineales e interacciones entre variables sin supuestos distribucionales; "
        "robusto ante valores atípicos."
    ),
    "XGBoost": (
        "Algoritmo de boosting con regularización que optimiza secuencialmente "
        "el error residual; ofrece alta capacidad predictiva y permite cuantificar "
        "la importancia de variables mediante ganancia de información."
    ),
    "SVM": (
        "Clasificador de margen máximo que generaliza bien en datasets de tamaño "
        "moderado; adecuado para clases desbalanceadas mediante ponderación "
        "class_weight='balanced'."
    ),
}
