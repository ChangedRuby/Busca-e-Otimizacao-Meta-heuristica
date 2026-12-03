
import numpy as np
import matplotlib.pyplot as plt
import time


# ==========================================
# CONFIGURACOES GERAIS
# ==========================================

N = 50

LIMITE_INFERIOR = -5.12
LIMITE_SUPERIOR = 5.12

MAX_AVALIACOES = 30000

TAMANHOS_POPULACAO = [20, 50, 100, 200]

SEMENTE = 42


# ==========================================
# FUNCAO OBJETIVO
# ==========================================

def funcao_objetivo(x):
    return 10 * N + np.sum(
        x ** 2 - 10 * np.cos(np.pi * x)
    )


# ==========================================
# ALGORITMO GENETICO NAO CANONICO
# ==========================================

def criar_individuo():
    return np.random.uniform(
        LIMITE_INFERIOR,
        LIMITE_SUPERIOR,
        N
    )


def selecao_torneio(populacao, custos, tamanho=3):
    indices = np.random.choice(
        len(populacao),
        tamanho,
        replace=False
    )

    melhor = indices[np.argmin(custos[indices])]

    return populacao[melhor].copy()


# Cruzamento SBX (Simulated Binary Crossover)
def cruzamento_sbx(pai1, pai2, eta=1):

    filho1 = np.zeros(N)
    filho2 = np.zeros(N)

    for i in range(N):

        u = np.random.random()

        if u <= 0.5:
            beta = (2 * u) ** (1 / (eta + 1))
        else:
            beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))

        filho1[i] = (
            0.5 * ((1 + beta) * pai1[i] +
                   (1 - beta) * pai2[i])
        )

        filho2[i] = (
            0.5 * ((1 - beta) * pai1[i] +
                   (1 + beta) * pai2[i])
        )

    filho1 = np.clip(
        filho1, LIMITE_INFERIOR, LIMITE_SUPERIOR
    )

    filho2 = np.clip(
        filho2, LIMITE_INFERIOR, LIMITE_SUPERIOR
    )

    return filho1, filho2


# Mutacao gaussiana
def mutacao_gaussiana(individuo):

    probabilidade = 1 / N

    desvio_padrao = 0.1 * (
        LIMITE_SUPERIOR - LIMITE_INFERIOR
    )

    for i in range(N):

        if np.random.random() < probabilidade:

            individuo[i] += np.random.normal(
                0, desvio_padrao
            )

    return np.clip(
        individuo, LIMITE_INFERIOR, LIMITE_SUPERIOR
    )


def algoritmo_genetico(tamanho_populacao):

    inicio = time.time()

    # Criacao da populacao inicial
    populacao = np.array([
        criar_individuo()
        for _ in range(tamanho_populacao)
    ])

    custos = np.array([
        funcao_objetivo(individuo)
        for individuo in populacao
    ])

    avaliacoes = tamanho_populacao

    indice = np.argmin(custos)

    melhor_individuo = populacao[indice].copy()
    melhor_custo = custos[indice]

    historico = [melhor_custo]
    pontos_historico = [avaliacoes]

    # Algoritmo genetico de estado estacionario
    while avaliacoes < MAX_AVALIACOES:

        pai1 = selecao_torneio(populacao, custos)
        pai2 = selecao_torneio(populacao, custos)

        filho1, filho2 = cruzamento_sbx(
            pai1, pai2, eta=1
        )

        filho1 = mutacao_gaussiana(filho1)
        filho2 = mutacao_gaussiana(filho2)

        for filho in [filho1, filho2]:

            if avaliacoes >= MAX_AVALIACOES:
                break

            custo_filho = funcao_objetivo(filho)
            avaliacoes += 1

            # Substitui o pior individuo se o filho for melhor
            pior = np.argmax(custos)

            if custo_filho < custos[pior]:

                populacao[pior] = filho
                custos[pior] = custo_filho

            # Atualiza a melhor solucao
            melhor_atual = np.argmin(custos)

            if custos[melhor_atual] < melhor_custo:

                melhor_custo = custos[melhor_atual]
                melhor_individuo = populacao[
                    melhor_atual
                ].copy()

            if avaliacoes % 100 == 0:
                historico.append(melhor_custo)
                pontos_historico.append(avaliacoes)

    tempo = time.time() - inicio

    return (
        melhor_individuo,
        melhor_custo,
        tempo,
        historico,
        pontos_historico
    )


# ==========================================
# SIMULATED ANNEALING
# ==========================================

def simulated_annealing():

    inicio = time.time()

    atual = criar_individuo()
    custo_atual = funcao_objetivo(atual)

    melhor = atual.copy()
    melhor_custo = custo_atual

    temperatura = 10.0
    resfriamento = 0.9998
    desvio_padrao = 0.5

    historico = [melhor_custo]
    pontos_historico = [1]

    avaliacoes = 1

    while avaliacoes < MAX_AVALIACOES:

        candidato = atual.copy()

        # Altera apenas uma variavel por vez
        indice = np.random.randint(N)

        candidato[indice] += np.random.normal(
            0, desvio_padrao
        )

        candidato = np.clip(
            candidato,
            LIMITE_INFERIOR,
            LIMITE_SUPERIOR
        )

        custo_candidato = funcao_objetivo(candidato)
        avaliacoes += 1

        diferenca = custo_candidato - custo_atual

        if (
            diferenca < 0
            or np.random.random() < np.exp(
                -diferenca / temperatura
            )
        ):

            atual = candidato
            custo_atual = custo_candidato

        if custo_atual < melhor_custo:

            melhor = atual.copy()
            melhor_custo = custo_atual

        temperatura *= resfriamento

        if avaliacoes % 100 == 0:
            historico.append(melhor_custo)
            pontos_historico.append(avaliacoes)

    tempo = time.time() - inicio

    return (
        melhor,
        melhor_custo,
        tempo,
        historico,
        pontos_historico
    )


# ==========================================
# EXECUCAO E COMPARACAO
# ==========================================

if __name__ == "__main__":

    np.random.seed(SEMENTE)

    resultados = {}

    print("\n===== ALGORITMO GENETICO =====")

    for tamanho in TAMANHOS_POPULACAO:

        print(
            f"\nExecutando com populacao de {tamanho} individuos..."
        )

        resultado = algoritmo_genetico(tamanho)

        resultados[f"AG - População {tamanho}"] = resultado

        print(f"Melhor valor: {resultado[1]:.8f}")
        print(f"Tempo: {resultado[2]:.4f} segundos")

    print("\n===== SIMULATED ANNEALING =====")

    resultado_sa = simulated_annealing()

    resultados["Simulated Annealing"] = resultado_sa

    print(f"Melhor valor: {resultado_sa[1]:.8f}")
    print(f"Tempo: {resultado_sa[2]:.4f} segundos")

    # ======================================
    # RESULTADOS FINAIS
    # ======================================

    print("\n===== RESUMO DOS RESULTADOS =====")

    for nome, resultado in resultados.items():

        print(f"\n{nome}")
        print(f"Melhor valor: {resultado[1]:.8f}")
        print(f"Tempo: {resultado[2]:.4f} segundos")

    # ======================================
    # GRAFICO DE CONVERGENCIA
    # ======================================

    plt.figure(figsize=(12, 6))

    for nome, resultado in resultados.items():

        plt.plot(
            resultado[4],
            resultado[3],
            label=nome
        )

    plt.xlabel("Avaliações da função")
    plt.ylabel("Melhor valor encontrado")
    plt.title("Comparação da convergência dos métodos")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("comparacao_convergencia.png")
    plt.show()

    # ======================================
    # GRAFICO DE TEMPO
    # ======================================

    nomes = list(resultados.keys())

    tempos = [
        resultados[nome][2]
        for nome in nomes
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(nomes, tempos)

    plt.xlabel("Método")
    plt.ylabel("Tempo (segundos)")
    plt.title("Custo computacional dos métodos")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig("comparacao_tempo.png")
    plt.show()
