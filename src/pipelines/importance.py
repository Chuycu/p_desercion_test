from core.config import FEATURES, FEATURE_A_DIMENSION, OUTPUT_DIR
from core.logger import log
from core.model_result import ModelResult



import numpy as np
import pandas as pd

def importancia_variables(result: ModelResult) -> pd.DataFrame:
    modelo = result.modelo

    if hasattr(modelo, "feature_importances_"):
        imp    = modelo.feature_importances_
        metodo = "Importancia (Gini)"
    elif hasattr(modelo, "coef_"):
        imp    = np.abs(modelo.coef_[0])
        metodo = "|Coeficiente| Logístico"
    else:
        log.warning("El modelo no expone importancia de variables.")
        return pd.DataFrame()

    df_imp = pd.DataFrame({
        "Variable"   : FEATURES,
        "Importancia": imp,
        "Dimensión"  : [FEATURE_A_DIMENSION[v] for v in FEATURES],  # O(1)
    }).sort_values("Importancia", ascending=False).reset_index(drop=True)

    df_imp["Rank"] = df_imp.index + 1
    log.info(f"\nTop-10 variables ({result.nombre} — {metodo}):")
    print(df_imp.head(10).to_string(index=False))

    df_imp.to_csv(OUTPUT_DIR / "importancia_variables.csv", index=False)
    return df_imp
