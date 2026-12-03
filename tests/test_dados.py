import pandas as pd

from src.dados import (
    contar_comodidades,
    converter_banheiros,
    converter_preco,
    limpar,
)


def test_converter_preco_remove_simbolo_e_milhar():
    s = pd.Series(["$513.00", "$3,761.43", None])
    assert converter_preco(s).tolist()[:2] == [513.0, 3761.43]
    assert pd.isna(converter_preco(s).iloc[2])


def test_converter_banheiros():
    s = pd.Series(["1 bath", "1.5 shared baths", "Half-bath", None])
    resultado = converter_banheiros(s)
    assert resultado.iloc[:3].tolist() == [1.0, 1.5, 0.5]
    assert pd.isna(resultado.iloc[3])


def test_contar_comodidades_tolera_json_invalido():
    s = pd.Series(['["Wifi", "TV"]', "[]", "quebrado", None])
    assert contar_comodidades(s).tolist() == [2, 0, 0, 0]


def test_limpar_descarta_preco_fora_da_faixa_e_estadia_longa():
    df = pd.DataFrame(
        {
            "price": ["$10.00", "$200.00", "$9,000.00", "$300.00", None],
            "minimum_nights": [1, 2, 1, 90, 1],
            "bathrooms_text": ["1 bath"] * 5,
            "amenities": ["[]"] * 5,
            "host_is_superhost": ["f", "t", "f", "f", "f"],
        }
    )
    resultado = limpar(df)
    assert resultado["price"].tolist() == [200.0]
    assert resultado["superhost"].tolist() == [True]
