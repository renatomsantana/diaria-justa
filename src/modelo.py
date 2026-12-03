"""Features, pipelines e avaliação dos modelos de preço."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAS = [
    "accommodates",
    "bedrooms",
    "beds",
    "banheiros",
    "n_comodidades",
    "minimum_nights",
    "availability_365",
    "number_of_reviews",
    "latitude",
    "longitude",
]
# A nota falta em quem nunca foi avaliado; o indicador de ausência preserva isso.
COM_AUSENCIA = ["review_scores_rating"]
CATEGORICAS = ["room_type", "property_type", "neighbourhood_cleansed"]
BINARIAS = ["superhost"]


def separar_alvo(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features e alvo. O alvo é log(preço), que é quase simétrico."""
    colunas = NUMERICAS + COM_AUSENCIA + CATEGORICAS + BINARIAS
    return df[colunas].copy(), np.log(df["price"])


def _pre_processador(escalar: bool) -> ColumnTransformer:
    numericas = [SimpleImputer(strategy="median")]
    if escalar:
        numericas.append(StandardScaler())
    return ColumnTransformer(
        [
            ("num", make_pipeline(*numericas), NUMERICAS),
            (
                "nota",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    *([StandardScaler()] if escalar else []),
                ),
                COM_AUSENCIA,
            ),
            (
                "cat",
                OneHotEncoder(
                    min_frequency=30,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                CATEGORICAS,
            ),
            ("bin", "passthrough", BINARIAS),
        ]
    )


def criar_modelos() -> dict[str, Pipeline]:
    return {
        "mediana": make_pipeline(_pre_processador(False), DummyRegressor(strategy="median")),
        "regressão linear (ridge)": make_pipeline(_pre_processador(True), Ridge(alpha=10)),
        "gradient boosting": make_pipeline(
            _pre_processador(False),
            HistGradientBoostingRegressor(
                learning_rate=0.08, max_iter=400, early_stopping=True, random_state=0
            ),
        ),
    }


def avaliar(modelo: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int = 5) -> dict:
    """Validação cruzada. Métricas em log e em reais (preço = exp(log))."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=0)
    previsto = cross_val_predict(modelo, X, y, cv=cv)
    return {
        "rmse_log": root_mean_squared_error(y, previsto),
        "r2_log": r2_score(y, previsto),
        "mae_reais": mean_absolute_error(np.exp(y), np.exp(previsto)),
        "erro_mediano_pct": float(np.median(np.abs(np.exp(previsto) / np.exp(y) - 1))),
    }
