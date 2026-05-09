from core.config import UMBRAL_BAJO, UMBRAL_MEDIO, OUTPUT_DIR
from core.logger import log


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

def visualizar_resultados(tabla_comparativa, df_importancia, reporte_alertas, X_test, y_test, mejor_modelo) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        "Sistema Predictivo de Deserción Estudiantil — ITM\n"
        "Analítica del Aprendizaje + Psicología Educativa",
        fontsize=14, fontweight="bold", y=1.01
    )
    colores = {"BAJO": "#2ecc71", "MEDIO": "#f39c12", "ALTO": "#e74c3c"}

    # Gráfico 1: Comparativa de métricas
    ax = axes[0, 0]
    metricas_plot = tabla_comparativa[["AUC-ROC","Recall","Precision","F1"]].T
    metricas_plot.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="white", linewidth=0.5)
    ax.set_title("Comparativa de Modelos", fontweight="bold")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Modelo", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Gráfico 2: Importancia de variables
    ax = axes[0, 1]
    top10       = df_importancia.head(10)
    colores_dim = {
        "Académica"              : "#3498db",
        "Socioeconómica"         : "#e74c3c",
        "Psicológica"            : "#9b59b6",
        "Integración y Vocacional": "#f39c12",
    }
    ax.barh(
        top10["Variable"][::-1],
        top10["Importancia"][::-1],
        color=[colores_dim.get(d, "gray") for d in top10["Dimensión"][::-1]],
        edgecolor="white",
    )
    ax.set_title("Top 10 Variables Predictivas", fontweight="bold")
    ax.set_xlabel("Importancia relativa")
    ax.legend(
        handles=[mpatches.Patch(facecolor=c, label=d) for d, c in colores_dim.items()],
        fontsize=7, loc="lower right"
    )
    ax.grid(axis="x", alpha=0.3)

    # Gráfico 3: Distribución de riesgo
    ax = axes[0, 2]
    conteo_riesgo = reporte_alertas["nivel_riesgo"].value_counts().reindex(["BAJO","MEDIO","ALTO"])
    _, _, autotexts = ax.pie(
        conteo_riesgo.values,
        labels=conteo_riesgo.index,
        colors=[colores[k] for k in conteo_riesgo.index],
        autopct="%1.1f%%", startangle=140, pctdistance=0.8,
    )
    for t in autotexts: t.set_fontsize(9)
    ax.set_title("Distribución de Niveles de Riesgo", fontweight="bold")

    # Gráfico 4: Curva ROC
    ax     = axes[1, 0]
    y_prob = mejor_modelo.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc    = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, color="#3498db", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.1, color="#3498db")
    ax.set_title("Curva ROC — Mejor Modelo", fontweight="bold")
    ax.set_xlabel("Tasa de Falsos Positivos")
    ax.set_ylabel("Tasa de Verdaderos Positivos")
    ax.legend(); ax.grid(alpha=0.3)

    # Gráfico 5: Matriz de Confusión
    ax     = axes[1, 1]
    y_pred = mejor_modelo.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Activo","Desertor"],
        yticklabels=["Activo","Desertor"],
        linewidths=1, linecolor="white",
    )
    ax.set_title("Matriz de Confusión", fontweight="bold")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real")

    # Gráfico 6: Distribución de probabilidades
    ax = axes[1, 2]
    for label, color, nombre in [(0,"#2ecc71","Activo"),(1,"#e74c3c","Desertor")]:
        ax.hist(y_prob[y_test == label], bins=30, alpha=0.65, color=color, label=nombre, edgecolor="white")
    ax.axvline(UMBRAL_BAJO,  color="#f39c12", linestyle="--", lw=1.5, label=f"Umbral BAJO ({UMBRAL_BAJO})")
    ax.axvline(UMBRAL_MEDIO, color="#e74c3c", linestyle="--", lw=1.5, label=f"Umbral ALTO ({UMBRAL_MEDIO})")
    ax.set_title("Distribución de Probabilidades", fontweight="bold")
    ax.set_xlabel("P(Deserción)"); ax.set_ylabel("Frecuencia")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "panel_resultados.png", dpi=150, bbox_inches="tight")
    log.info(f"Panel guardado → {OUTPUT_DIR / 'panel_resultados.png'}")
    plt.show()