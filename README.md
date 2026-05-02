# Proyecto Cuello

Pipeline de analisis de datos y modelado predictivo para estudiar dolor cervical en adolescentes. El proyecto integra exploracion de datos, entrenamiento de modelos, generacion de figuras y construccion automatica de un informe en PDF.

## Objetivo

Desarrollar y comparar modelos de clasificacion para identificar factores asociados al dolor cervical, con un flujo reproducible y orientado a reporte academico.

## Estructura principal

- `01_eda.py`: analisis exploratorio y tablas descriptivas.
- `02_modelos.py`: entrenamiento y evaluacion de modelos.
- `03_figuras.py`: generacion de figuras para resultados.
- `04_informe_pdf.py`: construccion del informe final en PDF.
- `config.py`: rutas, variables y parametros globales.
- `run_all.py`: ejecucion completa del pipeline.

## Requisitos

- Python 3.10 o superior.
- Dependencias: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `xgboost`, `joblib`, `reportlab`, `openpyxl`.

## Ejecucion

Ejecuta todo el flujo desde la raiz del proyecto:

```powershell
python run_all.py
```

Ejecucion por etapas (opcional):

```powershell
python 01_eda.py
python 02_modelos.py
python 03_figuras.py
python 04_informe_pdf.py
```

## Salidas

El pipeline crea resultados en `outputs/`:

- `outputs/tablas/`: tablas de descriptivos, comparacion y asociaciones.
- `outputs/figuras/`: graficos para analisis e informe.
- `outputs/informe_dolor_cervical.pdf`: informe final consolidado.

## Datos

El proyecto utiliza una base de datos en formato Excel. Ajusta rutas y nombres de hoja en `config.py` si tu archivo local cambia.

## Uso

Este repositorio esta orientado a trabajo academico y de investigacion aplicada.
