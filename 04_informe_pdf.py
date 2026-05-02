import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from datetime import date
from reportlab.lib                   import colors
from reportlab.lib.pagesizes         import A4
from reportlab.lib.units             import cm
from reportlab.lib.styles            import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums             import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus              import (SimpleDocTemplate, Paragraph, Spacer,
                                             Table, TableStyle, Image, PageBreak,
                                             HRFlowable, KeepTogether)
from reportlab.platypus.flowables    import BalancedColumns
from reportlab.graphics.shapes      import Drawing, Line

from config import (OUT_DIR, FIG_DIR, TAB_DIR, MODEL_COLORS,
                    MODEL_JUSTIFICATIONS, FEATURE_LABELS)

C_PRIMARY   = colors.HexColor("#1E3A5F")
C_ACCENT    = colors.HexColor("#2563EB")
C_LIGHT     = colors.HexColor("#EFF6FF")
C_GREEN     = colors.HexColor("#16A34A")
C_RED       = colors.HexColor("#DC2626")
C_GRAY      = colors.HexColor("#6B7280")
C_LGRAY     = colors.HexColor("#F3F4F6")
C_WHITE     = colors.white
C_BLACK     = colors.black

W, H = A4

def build_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["cover_title"] = ParagraphStyle(
        "cover_title", parent=base["Title"],
        fontSize=24, textColor=C_WHITE, alignment=TA_CENTER,
        spaceAfter=12, fontName="Helvetica-Bold", leading=30,
    )
    styles["cover_sub"] = ParagraphStyle(
        "cover_sub", parent=base["Normal"],
        fontSize=13, textColor=C_WHITE, alignment=TA_CENTER,
        spaceAfter=6, fontName="Helvetica",
    )
    styles["h1"] = ParagraphStyle(
        "h1", parent=base["Heading1"],
        fontSize=16, textColor=C_PRIMARY, fontName="Helvetica-Bold",
        spaceBefore=18, spaceAfter=8, borderPad=0,
    )
    styles["h2"] = ParagraphStyle(
        "h2", parent=base["Heading2"],
        fontSize=12, textColor=C_ACCENT, fontName="Helvetica-Bold",
        spaceBefore=12, spaceAfter=6,
    )
    styles["body"] = ParagraphStyle(
        "body", parent=base["Normal"],
        fontSize=10, textColor=C_BLACK, fontName="Helvetica",
        spaceAfter=6, leading=15, alignment=TA_JUSTIFY,
    )
    styles["body_small"] = ParagraphStyle(
        "body_small", parent=base["Normal"],
        fontSize=8.5, textColor=C_GRAY, fontName="Helvetica",
        spaceAfter=4, leading=12,
    )
    styles["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"],
        fontSize=8.5, textColor=C_GRAY, fontName="Helvetica-Oblique",
        alignment=TA_CENTER, spaceAfter=12, spaceBefore=4,
    )
    styles["highlight"] = ParagraphStyle(
        "highlight", parent=base["Normal"],
        fontSize=10, textColor=C_PRIMARY, fontName="Helvetica-Bold",
        spaceAfter=6, leading=15,
        backColor=C_LIGHT, borderPad=8, leftIndent=8,
    )
    styles["bullet"] = ParagraphStyle(
        "bullet", parent=base["Normal"],
        fontSize=10, textColor=C_BLACK, fontName="Helvetica",
        spaceAfter=4, leading=14, leftIndent=16, bulletIndent=8,
    )
    return styles

def make_table(data, col_widths=None, header_color=C_PRIMARY):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND",  (0, 0), (-1, 0),  header_color),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  C_WHITE),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  9),
        ("ALIGN",       (0, 0), (-1, 0),  "CENTER"),
        ("BOTTOMPADDING",(0, 0),(-1, 0),  8),
        ("TOPPADDING",  (0, 0), (-1, 0),  8),
        ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_LGRAY]),
        ("ALIGN",       (1, 1), (-1, -1), "CENTER"),
        ("ALIGN",       (0, 1), (0, -1),  "LEFT"),
        ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("BOTTOMPADDING",(0, 1),(-1, -1), 5),
        ("TOPPADDING",  (0, 1), (-1, -1), 5),
    ]
    t.setStyle(TableStyle(style))
    return t

def safe_image(path, width=14*cm, caption=None, styles=None):
    elements = []
    if Path(path).exists():
        elements.append(Image(str(path), width=width,
                              height=width * 0.62, kind="proportional"))
        if caption and styles:
            elements.append(Paragraph(caption, styles["caption"]))
    return elements

def section_resumen_ejecutivo(s, styles):
    s.append(Paragraph("1. Resumen Ejecutivo", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))
    s.append(Paragraph(
        "Este informe presenta los resultados del análisis predictivo de dolor cervical "
        "en una cohorte de adolescentes escolares. Se evaluaron cuatro modelos de "
        "aprendizaje automático con el objetivo de identificar los factores más "
        "relevantes asociados con la presencia de dolor de cuello y construir "
        "herramientas predictivas comparables al modelo de referencia (Regresión Logística en R, AUC=0.76).",
        styles["body"],
    ))

    try:
        df_m = pd.read_csv(TAB_DIR / "tabla_comparativa_modelos.csv")
        best = df_m.loc[df_m["AUC"].idxmax()]
        kpi_data = [
            ["303", "Adolescentes\nanalizados"],
            ["24.5%", "Prevalencia de\ndolor cervical"],
            [f"{best['AUC']:.3f}", f"Mejor AUC\n({best['Modelo']})"],
            ["4", "Modelos\nevaluados"],
        ]
        kpi_table = Table(
            [[Paragraph(f"<b><font size='18' color='#1E3A5F'>{v}</font></b><br/>"
                        f"<font size='8' color='#6B7280'>{l}</font>", styles["body"])
              for v, l in kpi_data]],
            colWidths=[4 * cm] * 4,
        )
        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), C_LIGHT),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
            ("BOX",        (0, 0), (-1, -1), 1, C_ACCENT),
            ("INNERGRID",  (0, 0), (-1, -1), 0.5, C_ACCENT),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING",(0,0),(-1,-1),  12),
        ]))
        s.append(Spacer(1, 8))
        s.append(kpi_table)
    except Exception:
        pass

    s.append(Spacer(1, 10))
    s.append(Paragraph(
        "Los hallazgos principales indican que la <b>edad</b> y las "
        "<b>alteraciones del sueño</b> son los predictores más consistentes "
        "del dolor cervical en adolescentes, resultado coherente con el "
        "modelo de referencia desarrollado en R.",
        styles["highlight"],
    ))


def section_descripcion_muestra(s, styles):
    s.append(PageBreak())
    s.append(Paragraph("2. Descripción de la Muestra", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))

    s.append(Paragraph(
        "La muestra estuvo conformada por 303 adolescentes en edad escolar. "
        "La variable de interés (dolor cervical) presentó una distribución "
        "desbalanceada con 24.5% de casos positivos (n=40 con dolor, n=123 sin dolor "
        "en el subconjunto del modelo de referencia; n=303 total).",
        styles["body"],
    ))

    fpath = TAB_DIR / "tabla1_descriptivos.csv"
    if fpath.exists():
        df_t1 = pd.read_csv(fpath)
        header = [["Variable", "Total", "Con dolor", "Sin dolor", "p-valor"]]
        rows   = df_t1.values.tolist()
        data   = header + rows
        widths = [5.5*cm, 3*cm, 3*cm, 3*cm, 2.5*cm]
        s.append(Spacer(1, 8))
        s.append(make_table(data, widths))
        s.append(Paragraph(
            "Tabla 1. Características de la población según presencia de dolor cervical. "
            "Valores en negrilla indican p<0.05. Media (DE) para variables continuas; "
            "n [%] para variables categóricas.",
            styles["caption"],
        ))

    s += safe_image(FIG_DIR / "fig1_boxplots_por_grupo.png",
                    width=16*cm, caption="Figura 1. Distribución de variables continuas por grupo.", styles=styles)
    s += safe_image(FIG_DIR / "fig2_correlacion.png",
                    width=13*cm, caption="Figura 2. Matriz de correlación de variables.", styles=styles)


def section_metodologia(s, styles):
    s.append(PageBreak())
    s.append(Paragraph("3. Metodología", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))

    s.append(Paragraph("3.1 Diseño y participantes", styles["h2"]))
    s.append(Paragraph(
        "Se realizó un análisis predictivo de corte transversal en una muestra de 303 "
        "adolescentes en edad escolar (grados 6° a 11°). La variable de desenlace fue "
        "la presencia de dolor cervical autorreportada mediante el Cuestionario Nórdico "
        "Musculoesquelético (NMQ), codificada de forma binaria (0=ausencia, 1=presencia). "
        "Las variables predictoras incluyeron características sociodemográficas, "
        "biomecánicas y de estilo de vida.",
        styles["body"],
    ))

    s.append(Paragraph("3.2 Variables del estudio", styles["h2"]))
    var_rows = [
        ["Variable", "Instrumento / Descripción", "Escala"],
        ["Edad", "Registro demográfico", "Años"],
        ["Sexo", "Registro demográfico", "0=Hombre, 1=Mujer"],
        ["IMC", "Índice de Masa Corporal", "kg/m²"],
        ["Actividad física (PAQ-A)", "Cuestionario Internacional de Actividad Física", "1.0–5.0"],
        ["Alteraciones del sueño", "Escala EASE", "0–70+"],
        ["Ángulo cervical con celular", "Fotogrametría postural", "Grados (°)"],
        ["Ángulo cervical espontáneo", "Fotogrametría postural", "Grados (°)"],
        ["Dependencia al móvil (TDM)", "Test de Dependencia al Móvil", "Puntaje continuo"],
        ["Grado escolar", "Registro académico", "1=Sexto a 6=Once"],
    ]
    s.append(make_table(var_rows, [4.5*cm, 6.5*cm, 4*cm]))
    s.append(Paragraph("Tabla 2. Variables predictoras incluidas en los modelos.", styles["caption"]))

    s.append(Paragraph("3.3 Modelos de aprendizaje automático", styles["h2"]))
    s.append(Paragraph(
        "Se entrenaron y evaluaron cuatro modelos de clasificación supervisada, "
        "seleccionados por su relevancia metodológica, interpretabilidad y capacidad "
        "de comparación con el modelo de referencia:",
        styles["body"],
    ))
    for name, just in MODEL_JUSTIFICATIONS.items():
        s.append(Paragraph(f"<b>• {name}:</b> {just}", styles["bullet"]))

    s.append(Spacer(1, 8))
    s.append(Paragraph("3.4 Partición y validación", styles["h2"]))
    s.append(Paragraph(
        "Los datos se dividieron en conjuntos de entrenamiento (80%) y prueba (20%) "
        "mediante muestreo estratificado. La validación interna se realizó con "
        "validación cruzada estratificada de 5 pliegues (k=5), reportando el AUC "
        "promedio ± desviación estándar. Para los modelos que requirieron escalado "
        "(Regresión Logística y SVM), se aplicó estandarización (StandardScaler) "
        "únicamente sobre el conjunto de entrenamiento, evitando fuga de información.",
        styles["body"],
    ))

    s.append(Paragraph("3.5 Métricas de evaluación", styles["h2"]))
    s.append(Paragraph(
        "Se reportaron las siguientes métricas para cada modelo, facilitando la "
        "comparación directa con el modelo de referencia (AUC=0.76):",
        styles["body"],
    ))
    metricas = [
        ("AUC-ROC", "Área bajo la curva ROC — métrica principal de discriminación"),
        ("Accuracy", "Exactitud global de clasificación"),
        ("Sensibilidad", "Proporción de casos con dolor correctamente identificados"),
        ("Especificidad", "Proporción de casos sin dolor correctamente identificados"),
        ("F1-Score", "Media armónica de precisión y sensibilidad"),
        ("AUC CV", "AUC media en validación cruzada k=5"),
    ]
    for m, desc in metricas:
        s.append(Paragraph(f"<b>• {m}:</b> {desc}.", styles["bullet"]))

    s.append(Spacer(1, 8))
    s.append(Paragraph("3.6 Software y reproducibilidad", styles["h2"]))
    s.append(Paragraph(
        "Los análisis se realizaron en Python 3.x utilizando las librerías: "
        "scikit-learn (modelos de clasificación y métricas), XGBoost (modelo de "
        "boosting), pandas y NumPy (manipulación de datos), matplotlib y seaborn "
        "(visualización). Se fijó una semilla aleatoria (random_state=42) para "
        "garantizar la reproducibilidad de los resultados.",
        styles["body"],
    ))


def section_resultados(s, styles):
    s.append(PageBreak())
    s.append(Paragraph("4. Resultados", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))

    s.append(Paragraph("4.1 Comparación de modelos", styles["h2"]))
    fpath = TAB_DIR / "tabla_comparativa_modelos.csv"
    if fpath.exists():
        df_m = pd.read_csv(fpath)
        cols = ["Modelo", "AUC", "AUC CV (media ± DE)", "Accuracy",
                "Sensibilidad", "Especificidad", "F1-Score"]
        cols = [c for c in cols if c in df_m.columns]
        header = [cols]
        rows   = df_m[cols].values.tolist()
        data   = header + rows
        widths = [4.5*cm] + [2.3*cm] * (len(cols)-1)
        tbl = Table(data, colWidths=widths, repeatRows=1)

        best_idx = df_m["AUC"].idxmax() + 1
        style = TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  C_PRIMARY),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  C_WHITE),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, 0),  8),
            ("ALIGN",       (0, 0), (-1, 0),  "CENTER"),
            ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE",    (0, 1), (-1, -1), 8),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),  [C_WHITE, C_LGRAY]),
            ("ALIGN",       (1, 1), (-1, -1), "CENTER"),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
            ("BACKGROUND",  (0, best_idx), (-1, best_idx), colors.HexColor("#DCFCE7")),
            ("BOTTOMPADDING",(0,0),(-1,-1),   5),
            ("TOPPADDING",  (0,0),(-1,-1),    5),
        ])
        tbl.setStyle(style)
        s.append(tbl)
        s.append(Paragraph(
            "Tabla 3. Métricas de desempeño por modelo en el conjunto de prueba. "
            "Fila resaltada = mejor AUC. Modelo de referencia en R: AUC=0.760.",
            styles["caption"],
        ))

    s += safe_image(FIG_DIR / "fig7_metricas_comparacion.png",
                    width=16*cm,
                    caption="Figura 3. Comparación de métricas entre modelos. "
                            "Línea punteada: AUC modelo de referencia en R (0.76).",
                    styles=styles)

    s.append(Paragraph("4.2 Curvas ROC", styles["h2"]))
    s += safe_image(FIG_DIR / "fig3_roc_curves.png",
                    width=12*cm,
                    caption="Figura 4. Curvas ROC superpuestas para los cuatro modelos.",
                    styles=styles)

    s.append(Paragraph("4.3 Matrices de confusión", styles["h2"]))
    s += safe_image(FIG_DIR / "fig4_confusion_matrices.png",
                    width=16*cm,
                    caption="Figura 5. Matrices de confusión en el conjunto de prueba.",
                    styles=styles)

    s.append(PageBreak())
    s.append(Paragraph("4.4 Métricas de asociación por variable", styles["h2"]))

    fpath_lr = TAB_DIR / "asociacion_regresión_logística.csv"
    if fpath_lr.exists():
        df_lr = pd.read_csv(fpath_lr)
        s.append(Paragraph("<b>Regresión Logística — Odds Ratios (IC 95%)</b>", styles["body"]))
        header = [["Variable", "OR", "IC 95%", "p-valor"]]
        data   = header + df_lr.values.tolist()
        s.append(make_table(data, [6*cm, 2.5*cm, 4*cm, 2.5*cm]))
        s.append(Paragraph("Tabla 4. OR e IC 95% para la Regresión Logística. **p<0.05.", styles["caption"]))

    s += safe_image(FIG_DIR / "fig6_or_forest_plot.png",
                    width=12*cm,
                    caption="Figura 6. Forest plot de OR para la Regresión Logística.",
                    styles=styles)

    s.append(Paragraph("<b>Importancia de variables — Random Forest, XGBoost y SVM</b>", styles["body"]))
    s += safe_image(FIG_DIR / "fig5_feature_importance.png",
                    width=16*cm,
                    caption="Figura 7. Importancia de variables por modelo.",
                    styles=styles)

    for name, fname in [("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("SVM", "svm")]:
        fp = TAB_DIR / f"asociacion_{fname}.csv"
        if fp.exists():
            df_i = pd.read_csv(fp)
            s.append(Paragraph(f"<b>{name}</b>", styles["body"]))
            header = [list(df_i.columns)]
            data   = header + df_i.values.tolist()
            s.append(make_table(data))
            s.append(Spacer(1, 6))


def section_discusion(s, styles):
    s.append(PageBreak())
    s.append(Paragraph("5. Discusión e Interpretación", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))
    s.append(Paragraph(
        "Los cuatro modelos evaluados ofrecen una capacidad discriminativa comparable "
        "al modelo de referencia en R (AUC=0.76), con variaciones en sensibilidad y "
        "especificidad que reflejan diferentes estrategias de optimización. "
        "La consistencia en la identificación de <b>edad</b> y <b>alteraciones del sueño</b> "
        "como predictores principales a través de múltiples enfoques metodológicos "
        "refuerza la robustez de estos hallazgos.",
        styles["body"],
    ))
    s.append(Spacer(1, 6))
    s.append(Paragraph(
        "El desbalance de clases (75.5% sin dolor vs 24.5% con dolor) representa un "
        "desafío inherente al análisis. Todos los modelos fueron configurados con "
        "ponderación de clases (<i>class_weight='balanced'</i>) para mitigar el sesgo "
        "hacia la clase mayoritaria, lo que explica los niveles de sensibilidad obtenidos.",
        styles["body"],
    ))
    s.append(Spacer(1, 6))
    s.append(Paragraph(
        "Los parámetros posturales cervicales (ángulo con celular y ángulo espontáneo) "
        "no mostraron asociación significativa en ninguno de los modelos, resultado "
        "coherente con el modelo de referencia. Esto sugiere que los factores "
        "biomecánicos medidos no explican de manera independiente la presencia de dolor "
        "cervical en esta población escolar.",
        styles["body"],
    ))


def section_conclusiones(s, styles):
    s.append(Paragraph("6. Conclusiones", styles["h1"]))
    s.append(HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=10))
    conclusiones = [
        "Se construyeron y evaluaron cuatro modelos predictivos de dolor cervical en adolescentes, todos con AUC comparable al modelo de referencia en R.",
        "La edad y las alteraciones del sueño emergen como los predictores más consistentes y relevantes en todos los modelos evaluados.",
        "Los modelos de ensamble (Random Forest y XGBoost) ofrecen interpretabilidad adicional mediante importancia de variables.",
        "Los factores biomecánicos posturales no mostraron asociación estadísticamente significativa con el dolor cervical, sugiriendo que otros factores sistémicos predominan en esta población.",
        "Los resultados son robustos y reproducibles, habiendo sido validados mediante validación cruzada estratificada.",
    ]
    for c in conclusiones:
        s.append(Paragraph(f"• {c}", styles["bullet"]))


class HeaderFooterCanvas:
    def __init__(self, doc_title=""):
        self.doc_title = doc_title

    def __call__(self, canvas, doc):
        canvas.saveState()
        page_num = canvas.getPageNumber()

        if page_num > 1:
            canvas.setFillColor(C_PRIMARY)
            canvas.rect(1.5*cm, H - 1.3*cm, W - 3*cm, 0.5*cm, fill=1, stroke=0)
            canvas.setFillColor(C_WHITE)
            canvas.setFont("Helvetica", 7.5)
            canvas.drawString(1.7*cm, H - 1.12*cm, self.doc_title)
            canvas.drawRightString(W - 1.5*cm, H - 1.12*cm, "Análisis de Dolor Cervical en Adolescentes")

            canvas.setFillColor(C_LGRAY)
            canvas.rect(1.5*cm, 1*cm, W - 3*cm, 0.4*cm, fill=1, stroke=0)
            canvas.setFillColor(C_GRAY)
            canvas.setFont("Helvetica", 7.5)
            canvas.drawString(1.7*cm, 1.12*cm, f"Página {page_num}")
            canvas.drawRightString(W - 1.5*cm, 1.12*cm,
                                   f"Generado: {date.today().strftime('%d/%m/%Y')}")

        canvas.restoreState()


def build_cover(styles):
    elements = []
    cover_data = [[
        Paragraph(
            "<b>ANÁLISIS PREDICTIVO DE DOLOR CERVICAL<br/>EN ADOLESCENTES ESCOLARES</b>",
            styles["cover_title"]
        )
    ]]
    cover_table = Table(cover_data, colWidths=[W - 3*cm])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, -1), C_PRIMARY),
        ("TOPPADDING",   (0, 0), (-1, -1), 40),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 40),
        ("LEFTPADDING",  (0, 0), (-1, -1), 20),
        ("RIGHTPADDING", (0, 0), (-1, -1), 20),
        ("BOX",          (0, 0), (-1, -1), 0, C_PRIMARY),
    ]))
    elements.append(Spacer(1, 3*cm))
    elements.append(cover_table)
    elements.append(Spacer(1, 1.2*cm))

    meta = [
        ["Proyecto:", "Trabajo de grado — Dolor cervical en adolescentes"],
        ["Equipo:", "Esteban, Juan Felipe y colaboradores"],
        ["Metodología:", "Machine Learning — Clasificación supervisada"],
        ["Software:", "Python 3.x | scikit-learn | XGBoost"],
        ["Fecha:", date.today().strftime("%d de %B de %Y")],
        ["Versión:", "1.0"],
    ]
    meta_table = Table(meta, colWidths=[3.5*cm, 11.5*cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME",   (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",   (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",   (0, 0), (-1, -1), 10),
        ("TEXTCOLOR",  (0, 0), (0, -1), C_PRIMARY),
        ("TEXTCOLOR",  (1, 0), (1, -1), C_BLACK),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEABOVE",  (0, 0), (-1, 0), 0.5, C_ACCENT),
        ("LINEBELOW",  (0, -1),(-1, -1), 0.5, C_ACCENT),
    ]))
    elements.append(meta_table)
    elements.append(PageBreak())
    return elements


def build_report():
    out_path = OUT_DIR / "informe_dolor_cervical.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.5*cm, rightMargin=1.5*cm,
        topMargin=2*cm,    bottomMargin=2*cm,
        title="Análisis Predictivo — Dolor Cervical en Adolescentes",
        author="Esteban & Juan Felipe",
    )

    styles   = build_styles()
    hf       = HeaderFooterCanvas("Informe de Análisis")
    elements = []

    elements += build_cover(styles)

    section_resumen_ejecutivo(elements, styles)
    section_descripcion_muestra(elements, styles)
    section_metodologia(elements, styles)
    section_resultados(elements, styles)
    section_discusion(elements, styles)
    section_conclusiones(elements, styles)

    doc.build(elements, onFirstPage=hf, onLaterPages=hf)
    print(f"\nInforme PDF generado: {out_path}")
    return out_path


if __name__ == "__main__":
    print("=" * 60)
    print("  INFORME PDF — Dolor de Cuello en Adolescentes")
    print("=" * 60)
    build_report()
