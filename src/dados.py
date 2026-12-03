"""Leitura e limpeza dos anúncios do Inside Airbnb (Rio de Janeiro)."""

import json
from pathlib import Path

import pandas as pd

CAMINHO_PADRAO = Path("data/raw/listings.csv.gz")

# Faixa de diária (R$) mantida na análise. O corte superior descarta cerca de
# 1,6% dos anúncios (preços acima de R$ 5 mil, até R$ 587 mil), que dominariam
# o erro quadrático; o inferior pega só 2 casos e é uma salvaguarda.
PRECO_MIN = 30
PRECO_MAX = 5000
# Só estadias de curta duração: anúncios de mensalista têm outra dinâmica de preço.
NOITES_MAX = 30

COLUNAS = [
    "price",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_text",
    "latitude",
    "longitude",
    "minimum_nights",
    "availability_365",
    "number_of_reviews",
    "review_scores_rating",
    "host_is_superhost",
    "amenities",
]


def ler_anuncios(caminho: Path = CAMINHO_PADRAO) -> pd.DataFrame:
    return pd.read_csv(caminho, usecols=COLUNAS)


def converter_preco(serie: pd.Series) -> pd.Series:
    """'$1,234.50' -> 1234.5. Valores ausentes continuam NaN."""
    return pd.to_numeric(serie.str.replace(r"[$,]", "", regex=True), errors="coerce")


def converter_banheiros(serie: pd.Series) -> pd.Series:
    """Extrai o número de '1.5 shared baths'. 'Half-bath' vale 0.5."""
    texto = serie.fillna("").str.lower()
    numero = pd.to_numeric(texto.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    return numero.fillna(texto.str.contains("half").map({True: 0.5}))


def contar_comodidades(serie: pd.Series) -> pd.Series:
    def contar(valor: str) -> int:
        try:
            return len(json.loads(valor))
        except (TypeError, ValueError):
            return 0

    return serie.map(contar)


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Devolve só os anúncios com preço válido, já com colunas tratadas."""
    out = df.copy()
    out["price"] = converter_preco(out["price"])
    out["banheiros"] = converter_banheiros(out["bathrooms_text"])
    out["n_comodidades"] = contar_comodidades(out["amenities"])
    out["superhost"] = out["host_is_superhost"].eq("t")
    out = out.drop(columns=["bathrooms_text", "amenities", "host_is_superhost"])

    dentro = out["price"].between(PRECO_MIN, PRECO_MAX)
    curto = out["minimum_nights"].fillna(1) <= NOITES_MAX
    return out[dentro & curto].reset_index(drop=True)
