from core.config import FEATURES, TARGET, TEST_SIZE, RANDOM_STATE
from core.logger import log



import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def preprocesar(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    imputer = SimpleImputer(strategy="median")
    X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

    scaler  = StandardScaler()
    X_sc    = pd.DataFrame(scaler.fit_transform(X_imp), columns=FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    log.info(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test, scaler, imputer