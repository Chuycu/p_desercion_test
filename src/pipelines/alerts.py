from core.config import UMBRAL_BAJO, UMBRAL_MEDIO, OUTPUT_DIR
from core.logger import log
from core.model_result import ModelResult


import pandas as pd

class SistemaAlertas:
    ACCIONES = {
        "BAJO"  : "Seguimiento semestral estándar.",
        "MEDIO" : "Citar a tutoría académica en las próximas 2 semanas.",
        "ALTO"  : "ALERTA CRÍTICA — Activar protocolo de acompañamiento inmediato.",
    }

    def __init__(self, umbral_bajo=UMBRAL_BAJO, umbral_medio=UMBRAL_MEDIO):
        self.umbral_bajo  = umbral_bajo
        self.umbral_medio = umbral_medio

    def clasificar(self, prob: float) -> str:
        if prob < self.umbral_bajo:
            return "BAJO"
        elif prob < self.umbral_medio:
            return "MEDIO"
        return "ALTO"

    def generar_reporte(self, result: ModelResult, X_test) -> pd.DataFrame:
        probs   = result.probabilidad(X_test)
        niveles = [self.clasificar(p) for p in probs]

        reporte = pd.DataFrame({
            "id_estudiante"         : X_test.index,
            "probabilidad_desercion": probs.round(4),
            "nivel_riesgo"          : niveles,
            "prediccion_binaria"    : result.predecir(X_test),
            "accion_recomendada"    : [self.ACCIONES[n] for n in niveles],
        }).sort_values("probabilidad_desercion", ascending=False).reset_index(drop=True)

        log.info(f"\nResumen:\n{reporte['nivel_riesgo'].value_counts().to_string()}")
        reporte.to_csv(OUTPUT_DIR / "reporte_alertas.csv", index=False)
        return reporte
