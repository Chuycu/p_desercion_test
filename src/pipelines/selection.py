from core.logger import log
from core.model_result import ModelResult


import pandas as pd

def seleccionar_mejor_modelo(resultados: dict, tabla: pd.DataFrame) -> ModelResult:
    mejor_nombre = tabla["Recall"].idxmax()
    mejor_result = resultados[mejor_nombre]
    log.info(f"Mejor modelo: {mejor_nombre} (Recall={tabla.loc[mejor_nombre,'Recall']:.4f})")
    return mejor_result