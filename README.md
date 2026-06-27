# ⚽ Gol Certo

Modelo preditivo de resultados da Copa do Mundo 2026 com otimização de palpites por bolão.

## O que faz

- Prevê probabilidades de vitória, empate e derrota para qualquer confronto
- Calcula o placar mais provável usando distribuição de Poisson
- Otimiza palpites de acordo com as regras específicas do seu bolão
- Dashboard interativo via Streamlit

## Resultado

Nos primeiros 8 jogos da Copa 2026, o modelo acumulou o dobro de pontos de quem chutou apenas o placar mais provável.

Validado com **Log-Loss de 1.0025** contra as Copas de 2018 e 2022 — modelo aleatório marca 1.0986.

## Como funciona

1. **Dados**: 2.640 jogos internacionais desde 2018, filtrados e ponderados por tipo de competição
2. **Força ofensiva/defensiva**: índices calculados com média ponderada e decaimento temporal de 0.95
3. **Ranking FIFA**: integrado via ensemble 70/30 com dados históricos
4. **Grid Search**: 54 combinações de hiperparâmetros testadas para encontrar o modelo ótimo
5. **Distribuição de Poisson**: modela gols como eventos probabilísticos independentes
6. **Otimizador de bolão**: calcula o palpite que maximiza sua pontuação nas regras do seu bolão específico

## Estrutura do projeto
