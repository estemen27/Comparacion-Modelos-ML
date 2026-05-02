import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def step(n, title):
    print(f"\n{'='*60}")
    print(f"  PASO {n}: {title}")
    print(f"{'='*60}")

def run_pipeline():
    start = time.time()
    print("\n INICIANDO PIPELINE — Dolor de Cuello en Adolescentes")

    step(1, "Análisis Exploratorio de Datos (EDA)")
    from importlib import import_module
    eda = import_module("01_eda")
    eda.main() if hasattr(eda, "main") else exec(open("01_eda.py").read())

    step(2, "Entrenamiento de Modelos y Métricas")
    import runpy
    runpy.run_path("02_modelos.py", run_name="__main__")

    step(3, "Generación de Figuras")
    runpy.run_path("03_figuras.py", run_name="__main__")

    step(4, "Generación del Informe PDF")
    runpy.run_path("04_informe_pdf.py", run_name="__main__")

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETADO en {elapsed:.1f}s")
    print(f"  Informe: outputs/informe_dolor_cervical.pdf")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    import subprocess, sys, os
    os.chdir(Path(__file__).parent)

    scripts = ["01_eda.py", "02_modelos.py", "03_figuras.py", "04_informe_pdf.py"]
    total_start = time.time()

    for i, script in enumerate(scripts, 1):
        step(i, script)
        result = subprocess.run([sys.executable, script], capture_output=False)
        if result.returncode != 0:
            print(f"\nError en {script}. Revisa el output anterior.")
            sys.exit(1)

    elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETADO en {elapsed:.1f}s")
    print(f"  Informe: outputs/informe_dolor_cervical.pdf")
    print(f"{'='*60}\n")
