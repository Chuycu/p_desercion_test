from core.config import TARGET, DIMENSIONES, FEATURES
from core.logger import log



def analisis_exploratorio(df):
    log.info("── Análisis Exploratorio ──────────────────────────────")

    conteo = df[TARGET].value_counts()
    tasa   = df[TARGET].mean() * 100
    log.info(f"Distribución deserción → No: {conteo.get(0,0):,} | Sí: {conteo.get(1,0):,} | Tasa: {tasa:.1f}%")

    for dim, vars_ in DIMENSIONES.items():
        log.info(f"\n[{dim}]")
        print(df[vars_].describe().round(3).to_string())

    faltantes = df[FEATURES].isnull().sum()
    if faltantes.any():
        log.warning(f"Valores faltantes detectados:\n{faltantes[faltantes > 0]}")
    else:
        log.info("Sin valores faltantes.")