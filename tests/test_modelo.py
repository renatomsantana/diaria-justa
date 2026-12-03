import numpy as np
import pandas as pd

from src.modelo import avaliar, criar_modelos, separar_alvo


def _anuncios(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    hospedes = rng.integers(1, 7, n)
    return pd.DataFrame(
        {
            "price": 100 + 80 * hospedes + rng.normal(0, 20, n),
            "accommodates": hospedes,
            "bedrooms": hospedes // 2,
            "beds": hospedes,
            "banheiros": 1.0,
            "n_comodidades": rng.integers(5, 40, n),
            "minimum_nights": 1,
            "availability_365": rng.integers(0, 365, n),
            "number_of_reviews": rng.integers(0, 50, n),
            "latitude": -22.9,
            "longitude": -43.2,
            "review_scores_rating": np.where(rng.random(n) < 0.2, np.nan, 4.8),
            "room_type": "Entire home/apt",
            "property_type": "Entire rental unit",
            "neighbourhood_cleansed": rng.choice(["Centro", "Ipanema"], n),
            "superhost": rng.random(n) < 0.3,
        }
    )


def test_alvo_esta_em_log():
    df = _anuncios()
    _, y = separar_alvo(df)
    assert np.allclose(np.exp(y), df["price"])


def test_modelos_aceitam_nota_ausente_e_superam_a_mediana():
    X, y = separar_alvo(_anuncios())
    modelos = criar_modelos()
    base = avaliar(modelos["mediana"], X, y, folds=3)
    linear = avaliar(modelos["regressão linear (ridge)"], X, y, folds=3)
    assert linear["rmse_log"] < base["rmse_log"]
