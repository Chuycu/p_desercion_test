from core.config import RANDOM_STATE, CV_FOLDS
from core.logger import log
from core.model_result import ModelResult



from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

def definir_modelos() -> dict:
    return {
        "Regresión Logística": LogisticRegression(
            max_iter=1_000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
    }


def entrenar_modelos(modelos: dict, X_train, y_train) -> dict:
    cv         = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    resultados = {}

    for nombre, modelo in modelos.items():
        scores = cross_val_score(modelo, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        modelo.fit(X_train, y_train)
        result = ModelResult(
            nombre      = nombre,
            modelo      = modelo,
            cv_auc_mean = scores.mean(),
            cv_auc_std  = scores.std(),
        )
        log.info(f"{nombre:25s} | AUC-CV: {scores.mean():.4f} ± {scores.std():.4f}")
        resultados[nombre] = result

    return resultados