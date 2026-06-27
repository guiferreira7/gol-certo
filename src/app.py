import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
import pickle

st.set_page_config(
    page_title="Gol Certo",
    page_icon="⚽",
    layout="centered"
)

st.markdown("""
    <style>
    /* Geral */
    .block-container { padding-top: 2rem; max-width: 680px; }
    
    /* Header */
    .header { text-align: center; margin-bottom: 2rem; }
    .header h1 { font-size: 2.4rem; font-weight: 900; color: #00C853; margin: 0; }
    .header p { color: #888; font-size: 0.9rem; margin: 0; }

    /* Card principal do palpite */
    .palpite-hero {
        background: linear-gradient(135deg, #0D2818 0%, #1A1A1A 100%);
        border: 2px solid #00C853;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1.5rem 0;
    }
    .palpite-label {
        font-size: 0.8rem;
        color: #00C853;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .palpite-bolao {
        font-size: 0.85rem;
        color: #888;
        margin-bottom: 1rem;
    }
    .palpite-placar {
        font-size: 3.5rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1;
        margin: 0.5rem 0;
    }
    .palpite-times {
        font-size: 1rem;
        color: #888;
        margin-bottom: 0.8rem;
    }
    .palpite-pts {
        display: inline-block;
        background: #00C853;
        color: #000;
        font-weight: 800;
        font-size: 0.85rem;
        padding: 4px 14px;
        border-radius: 20px;
    }

    /* Métricas de probabilidade */
    .prob-container {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin: 1rem 0;
    }
    .prob-card {
        flex: 1;
        background: #1A1A1A;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .prob-label { font-size: 0.75rem; color: #888; margin-bottom: 0.3rem; }
    .prob-valor { font-size: 1.6rem; font-weight: 800; color: #fff; }
    .prob-win { color: #00C853; }

    /* Placares prováveis */
    .placares-titulo {
        font-size: 0.75rem;
        color: #888;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        margin-top: 1.5rem;
    }
    .placar-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0;
        border-bottom: 1px solid #2A2A2A;
    }
    .placar-rank { color: #555; font-size: 0.8rem; width: 20px; }
    .placar-txt { color: #fff; font-weight: 600; }
    .placar-prob { color: #00C853; font-weight: 700; font-size: 0.9rem; }

    /* Footer */
    .footer { text-align: center; color: #444; font-size: 0.75rem; margin-top: 2rem; }
    </style>
""", unsafe_allow_html=True)

# Carrega modelo
with open('../data/modelo_gol_certo_final.pkl', 'rb') as f:
    modelo = pickle.load(f)

forca_selecoes = modelo['forca_selecoes']
media_geral = modelo['media_geral']

# ── Funções de previsão ───────────────────────────────────────────────────────

def prever_jogo_final(time_a, time_b, max_gols=6):
    ia = forca_selecoes.loc[time_a, 'indice_ataque']
    da = forca_selecoes.loc[time_a, 'indice_defesa']
    ib = forca_selecoes.loc[time_b, 'indice_ataque']
    db = forca_selecoes.loc[time_b, 'indice_defesa']
    la = ia * db * media_geral
    lb = ib * da * media_geral
    matriz = np.zeros((max_gols+1, max_gols+1))
    for i in range(max_gols+1):
        for j in range(max_gols+1):
            matriz[i][j] = poisson.pmf(i, la) * poisson.pmf(j, lb)
    matriz = matriz / matriz.sum()
    return matriz, la, lb

# ── Funções de pontuação ──────────────────────────────────────────────────────

def calcular_pontos_meia_duzia(palpite_a, palpite_b, real_a, real_b):
    """
    Calcula pontos do bolão Meia Dúzia de Gato Pingado.

    10 pts — placar exato
     6 pts — gols do vencedor (acertou quem ganhou E os gols do vencedor)
     4 pts — diferença de gols (acertou vencedor E a diferença) / empate acertado
     2 pts — gols do perdedor (acertou vencedor E os gols do perdedor)
     1 pt  — só o vencedor
     0 pts — errou o vencedor
    """
    # Placar exato
    if palpite_a == real_a and palpite_b == real_b:
        return 10

    diff_real    = real_a - real_b
    diff_palpite = palpite_a - palpite_b

    acertou_vencedor = (
        (palpite_a > palpite_b and real_a > real_b) or
        (palpite_b > palpite_a and real_b > real_a) or
        (palpite_a == palpite_b and real_a == real_b)
    )

    # Se errou o vencedor, 0pts direto
    if not acertou_vencedor:
        return 0

    # Empate real + palpite empate → 4 pts (placar exato já tratado acima)
    if real_a == real_b and palpite_a == palpite_b:
        return 4

    # Gols do vencedor — acertou quem ganhou E os gols do vencedor
    if real_a > real_b and palpite_a == real_a:
        return 6
    if real_b > real_a and palpite_b == real_b:
        return 6

    # Diferença de gols — acertou vencedor E a diferença bate
    if diff_real == diff_palpite:
        return 4

    # Gols do perdedor — acertou vencedor E os gols do perdedor
    if real_a > real_b and palpite_b == real_b:
        return 2
    if real_b > real_a and palpite_a == real_a:
        return 2

    # Só o vencedor
    return 1


def calcular_pontos_bolao_geral(palpite_a, palpite_b, real_a, real_b):
    """
    Calcula pontos do Bolão Geral — pontos ACUMULAM.

    +5 pts — placar exato
    +3 pts — placar vencedor (acertou o vencedor — qualquer placar)
    +2 pts — diferença de gols (acertou vencedor E a diferença bate)
    +1 pt  — gols do perdedor (acertou vencedor E os gols do perdedor)
    +1 pt  — goleada extra (acertou vencedor E palpite tem diff >= 4)
    """
    pontos = 0

    acertou_vencedor = (
        (palpite_a > palpite_b and real_a > real_b) or
        (palpite_b > palpite_a and real_b > real_a) or
        (palpite_a == palpite_b and real_a == real_b)
    )

    diff_real    = real_a - real_b
    diff_palpite = palpite_a - palpite_b

    # Se errou o vencedor, 0pts direto
    if not acertou_vencedor:
        return 0

    # +5 placar exato
    if palpite_a == real_a and palpite_b == real_b:
        pontos += 5

    # +3 placar vencedor — só acertar o vencedor já vale (não vale em empate)
    if real_a != real_b:
        pontos += 3

    # +2 diferença de gols — acertou vencedor E a diferença bate
    if diff_real == diff_palpite:
        pontos += 2

    # +1 gols do perdedor — acertou vencedor E os gols do perdedor
    if real_a > real_b and palpite_b == real_b:
        pontos += 1
    elif real_b > real_a and palpite_a == real_a:
        pontos += 1

    # +1 goleada — acertou vencedor E palpite tem diff >= 4
    if real_a != real_b and abs(diff_palpite) >= 4:
        pontos += 1

    return pontos

# ── Otimizador de palpite ─────────────────────────────────────────────────────

def melhor_palpite(time_a, time_b, bolao, max_gols=6):
    matriz, la, lb = prever_jogo_final(time_a, time_b, max_gols)
    calc = calcular_pontos_meia_duzia if bolao == 'meia_duzia' else calcular_pontos_bolao_geral
    resultados = []
    for pa in range(max_gols+1):
        for pb in range(max_gols+1):
            pts = sum(
                matriz[ra][rb] * calc(pa, pb, ra, rb)
                for ra in range(max_gols+1)
                for rb in range(max_gols+1)
            )
            resultados.append((pa, pb, round(pts, 3)))
    top3 = sorted(resultados, key=lambda x: x[2], reverse=True)[:3]
    return top3[0], top3, la, lb

# ── Interface ─────────────────────────────────────────────────────────────────

# Header
st.markdown("""
    <div class="header">
        <h1>⚽ Gol Certo</h1>
        <p>Previsão inteligente para a Copa do Mundo 2026</p>
    </div>
""", unsafe_allow_html=True)

# Inputs
selecoes = sorted(forca_selecoes.index.tolist())
col1, col2 = st.columns(2)
with col1:
    time_a = st.selectbox("Time A", selecoes, index=selecoes.index('Brasil'))
with col2:
    time_b = st.selectbox("Time B", selecoes, index=selecoes.index('Argentina'))

bolao = st.radio(
    "Bolão",
    options=['meia_duzia', 'bolao_geral'],
    format_func=lambda x: '🎯 Meia Dúzia de Gato Pingado' if x == 'meia_duzia' else '🏆 Bolão Geral',
    horizontal=True
)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("Gerar Previsão →", use_container_width=True):
    matriz, la, lb = prever_jogo_final(time_a, time_b)
    melhor, top3, _, _ = melhor_palpite(time_a, time_b, bolao)

    prob_a      = round(np.tril(matriz, -1).sum() * 100, 1)
    prob_empate = round(np.trace(matriz) * 100, 1)
    prob_b      = round(np.triu(matriz, 1).sum() * 100, 1)

    bolao_nome = "Meia Dúzia de Gato Pingado" if bolao == 'meia_duzia' else "Bolão Geral"

    # Placar mais provável
    placar_provavel = sorted(
        [(i, j, round(matriz[i][j]*100, 2)) for i in range(7) for j in range(7)],
        key=lambda x: x[2], reverse=True
    )[0]

    # Card principal
    st.markdown(f"""
    <div class="palpite-hero">
        <div class="palpite-label">Melhor palpite para o bolão</div>
        <div class="palpite-bolao">{bolao_nome}</div>
        <div class="palpite-times">{time_a}</div>
        <div class="palpite-placar">{melhor[0]} x {melhor[1]}</div>
        <div class="palpite-times">{time_b}</div>
        <br>
        <span class="palpite-pts">{melhor[2]} pts esperados</span>
    </div>
    <div style="text-align:center; margin-top: 1rem; color: #888; font-size: 0.85rem;">
        Resultado mais provável: 
        <strong style="color:#fff">{time_a} {placar_provavel[0]} x {placar_provavel[1]} {time_b}</strong>
        <span style="color:#555"> · {placar_provavel[2]}% de chance</span>
    </div>
    """, unsafe_allow_html=True)

    # Probabilidades — verde apenas no favorito
    cor_a   = "prob-win" if prob_a >= prob_b and prob_a >= prob_empate else ""
    cor_emp = "prob-win" if prob_empate >= prob_a and prob_empate >= prob_b else ""
    cor_b   = "prob-win" if prob_b > prob_a and prob_b > prob_empate else ""

    st.markdown(f"""
    <div class="prob-container">
        <div class="prob-card">
            <div class="prob-label">Vitória {time_a}</div>
            <div class="prob-valor {cor_a}">{prob_a}%</div>
        </div>
        <div class="prob-card">
            <div class="prob-label">Empate</div>
            <div class="prob-valor {cor_emp}">{prob_empate}%</div>
        </div>
        <div class="prob-card">
            <div class="prob-label">Vitória {time_b}</div>
            <div class="prob-valor {cor_b}">{prob_b}%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top 3 placares
    with st.expander("Ver placares mais prováveis"):
        placares = sorted(
            [(i, j, round(matriz[i][j]*100, 2)) for i in range(7) for j in range(7)],
            key=lambda x: x[2], reverse=True
        )[:3]
        ranks = ["🥇", "🥈", "🥉"]
        for i, (ga, gb, prob) in enumerate(placares):
            st.markdown(f"{ranks[i]} **{time_a} {ga} x {gb} {time_b}** — {prob}%")

    # Footer
    st.markdown(f"""
    <div class="footer">
        Gols esperados: {time_a} {la:.2f} · {time_b} {lb:.2f}<br>
        Poisson · Ranking FIFA · Decaimento Temporal · Log-Loss 1.0315<br>
        Gol Certo © 2026
    </div>
    """, unsafe_allow_html=True)