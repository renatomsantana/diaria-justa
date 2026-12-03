# Preço de diárias no Rio de Janeiro

Modelo que estima a diária de um anúncio do Airbnb no Rio a partir de tamanho, tipo, localização e
histórico de avaliações, e uma análise do que mais pesa nesse preço.

## Resultado

Validação cruzada de 5 partições sobre 43.255 anúncios, prevendo `log(preço)`:

| Modelo | R² (log) | Erro absoluto médio | Erro relativo mediano |
| --- | --- | --- | --- |
| Mediana | 0,00 | R$ 344 | 43% |
| Regressão linear (ridge) | 0,50 | R$ 256 | 29% |
| Gradient boosting | 0,62 | R$ 224 | 25% |

Em um teste final com 20% dos anúncios separados antes do treino, o gradient boosting teve R² de 0,62 e
erro relativo mediano de 24,7%.

A localização é o fator mais importante: latitude e longitude somam cerca de 28% do impacto no modelo,
contra cerca de 28% de tamanho (quartos, hóspedes e banheiros).

![Importância das variáveis](docs/importancia.png)

## Como a análise está organizada

| Caderno | Conteúdo |
| --- | --- |
| `notebooks/01_exploracao.ipynb` | Distribuição do preço, tipo, bairro, localização e valores faltando |
| `notebooks/02_modelagem.ipynb` | Comparação dos três modelos com validação cruzada e análise do erro |
| `notebooks/03_explicacao.ipynb` | Teste final e explicação com SHAP |

O código reutilizável fica em `src/`: `dados.py` (leitura e limpeza) e `modelo.py` (variáveis, pipelines e
avaliação). Os testes estão em `tests/`.

## Decisões

- **Alvo em log.** O preço tem assimetria 3,1; no log cai para 0,34.
- **Faixa de preço.** Ficam anúncios entre R$ 30 e R$ 5.000 por diária e com estadia mínima de até 30
  noites. Isso descarta 10,3% dos anúncios, a maioria por falta de preço (4.100 sem preço, 761 acima de
  R$ 5 mil, 227 de longa permanência).
- **Nota ausente.** A nota média falta em 17,5% dos anúncios. Ela é imputada pela mediana e um indicador
  de ausência entra no modelo.
- **Bairros raros.** Categorias com menos de 30 anúncios são agrupadas.

## Limitações

- O erro relativo é maior nas pontas: 37% nos 20% mais baratos e 34% nos 20% mais caros.
- A validação é aleatória. Anúncios do mesmo prédio podem cair em treino e teste, então o erro para um
  bairro ou prédio novo tende a ser maior.
- O número de avaliações aparece como a quarta variável mais importante, mas reflete há quanto tempo o
  anúncio existe, e não um efeito causal sobre o preço.
- Não há fotos, descrição nem estado do imóvel, que também influenciam o preço.

## Como reproduzir

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # no Linux/macOS: .venv/bin/pip
```

Baixe `listings.csv.gz` do Rio em [Inside Airbnb](https://insideairbnb.com/get-the-data/) (coleta de
22/09/2026) e salve em `data/raw/listings.csv.gz`. O arquivo não vai para o Git.

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

## Dados

[Inside Airbnb](https://insideairbnb.com/), licença
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Testes

```
python -m pytest
```

Rodam também a cada push, via GitHub Actions.
