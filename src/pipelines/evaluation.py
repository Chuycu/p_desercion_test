from core.logger import log
from core.model_result import ModelResult



import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

def evaluar_modelo(result: ModelResult, X_test, y_test) -> dict:
    y_pred = result.predecir(X_test)
    y_prob = result.probabilidad(X_test)

    metricas = {
        "Accuracy" : round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall"   : round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1"       : round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC-ROC"  : round(roc_auc_score(y_test, y_prob), 4),
    }

    print(f"\n{'='*55}")
    print(f"  {result.nombre.upper()}")
    print(f"{'='*55}")
    for k, v in metricas.items():
        print(f"  {k:<12}: {v:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Activo','Desertor'])}")

    return metricas


def evaluar_todos(resultados: dict, X_test, y_test) -> pd.DataFrame:
    filas = []
    for nombre, result in resultados.items():
        metricas            = evaluar_modelo(result, X_test, y_test)
        metricas["Modelo"]  = nombre
        metricas["CV_AUC"]  = round(result.cv_auc_mean, 4)
        filas.append(metricas)

    tabla = pd.DataFrame(filas).set_index("Modelo")[
        ["CV_AUC", "AUC-ROC", "Recall", "Precision", "F1", "Accuracy"]
    ]
    log.info(f"\nComparativa de modelos:\n{tabla.to_string()}")
    return tabla

