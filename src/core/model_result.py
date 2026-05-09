
from dataclasses import dataclass
import numpy as np

@dataclass
class ModelResult:
    nombre     : str
    modelo     : object
    cv_auc_mean: float
    cv_auc_std : float

    def predecir(self, X):
        return self.modelo.predict(X)

    def probabilidad(self, X):
        return self.modelo.predict_proba(X)[:, 1]

    def __repr__(self):
        return (
            f"ModelResult(nombre={self.nombre}, "
            f"cv_auc={self.cv_auc_mean:.4f} ± {self.cv_auc_std:.4f})"
        )
