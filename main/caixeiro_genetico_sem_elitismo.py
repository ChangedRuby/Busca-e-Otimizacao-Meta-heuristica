import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter


ARQUIVO = "C:/Users/USER/Downloads/Busca-e-Otimizacao-Meta-heuristica/docs/CaixeiroGruposGA.csv"

TAMANHO_POPULACAO = 100
MAX_GERACOES = 1000

TAMANHO_TORNEIO = 3
TAXA_MUTACAO = 0.01

ELITISMO = False
NUM_ELITES = 2

SEED = 42

NUM_EXECUCOES = 10



def carregar_dados():
    dados = np.loadtxt(ARQUIVO, delimiter=",")

    coordenadas = dados[:, :3]
    regioes = dados[:, 3].astype(int)

    origem = coordenadas[regioes == 0]
    pontos = coordenadas[regioes != 0]

    return origem[0], pontos


def calcular_matriz_distancias(origem, pontos):
    todos_pontos = np.vstack([origem, pontos])

    diferencas = (
        todos_pontos[:, np.newaxis, :]
        - todos_pontos[np.newaxis, :, :]
    )

    distancias = np.sqrt(np.sum(diferencas ** 2, axis=2))

    return distancias


def calcular_custo(rota, distancias):
    indices = np.concatenate(([0], np.asarray(rota) + 1, [0]))
    return np.sum(distancias[indices[:-1], indices[1:]])


def criar_populacao(numero_individuos, numero_pontos):
    populacao = []

    for _ in range(numero_individuos):
        individuo = np.random.permutation(numero_pontos)
        populacao.append(individuo)

    return populacao


def selecao_torneio(populacao, custos):
    participantes = np.random.choice(
        len(populacao),
        TAMANHO_TORNEIO,
        replace=False
    )

    vencedor = participantes[np.argmin(custos[participantes])]

    return populacao[vencedor].copy()


def cruzamento(pai1, pai2):
    tamanho = len(pai1)

    corte1, corte2 = sorted(
        np.random.choice(tamanho, 2, replace=False)
    )

    def gerar_filho(p1, p2):
        filho = np.full(tamanho, -1)
        filho[corte1:corte2 + 1] = p1[corte1:corte2 + 1]

        utilizados = set(filho[corte1:corte2 + 1])
        genes = list(p2[corte2 + 1:]) + list(p2[:corte2 + 1])

        posicoes = (
            list(range(corte2 + 1, tamanho))
            + list(range(0, corte1))
        )

        indice = 0

        for gene in genes:
            if gene not in utilizados:
                posicao = posicoes[indice]
                filho[posicao] = gene
                utilizados.add(gene)
                indice += 1

        return filho

    filho1 = gerar_filho(pai1, pai2)
    filho2 = gerar_filho(pai2, pai1)

    return filho1, filho2


def mutacao(individuo):
    if np.random.random() < TAXA_MUTACAO:
        pos1, pos2 = np.random.choice(
            len(individuo), 2, replace=False
        )

        individuo[pos1], individuo[pos2] = (
            individuo[pos2],
            individuo[pos1]
        )

    return individuo


def algoritmo_genetico(distancias, distancia_aceitavel):
    numero_pontos = len(distancias) - 1

    populacao = criar_populacao(
        TAMANHO_POPULACAO,
        numero_pontos
    )

    melhor_rota = None
    melhor_custo = float("inf")

    historico_melhor = []
    historico_medio = []

    geracao_atingimento = None

    for geracao in range(MAX_GERACOES):
        custos = np.array([
            calcular_custo(individuo, distancias)
            for individuo in populacao
        ])

        indice_melhor = np.argmin(custos)

        if custos[indice_melhor] < melhor_custo:
            melhor_custo = custos[indice_melhor]
            melhor_rota = populacao[indice_melhor].copy()

        historico_melhor.append(melhor_custo)
        historico_medio.append(np.mean(custos))

        if (
            geracao_atingimento is None
            and melhor_custo <= distancia_aceitavel
        ):
            geracao_atingimento = geracao + 1

        nova_populacao = []

        if ELITISMO:
            melhores_indices = np.argsort(custos)[:NUM_ELITES]

            for indice in melhores_indices:
                nova_populacao.append(populacao[indice].copy())

        while len(nova_populacao) < TAMANHO_POPULACAO:
            pai1 = selecao_torneio(populacao, custos)
            pai2 = selecao_torneio(populacao, custos)

            filho1, filho2 = cruzamento(pai1, pai2)

            filho1 = mutacao(filho1)
            filho2 = mutacao(filho2)

            nova_populacao.append(filho1)

            if len(nova_populacao) < TAMANHO_POPULACAO:
                nova_populacao.append(filho2)

        populacao = nova_populacao

    return (
        melhor_rota,
        melhor_custo,
        historico_melhor,
        historico_medio,
        MAX_GERACOES,
        geracao_atingimento
    )


def mostrar_rota(origem, pontos, rota):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        pontos[:, 0],
        pontos[:, 1],
        pontos[:, 2],
        color="blue",
        label="Pontos",
        s=25
    )

    ax.scatter(
        origem[0],
        origem[1],
        origem[2],
        color="red",
        marker="*",
        s=200,
        label="Origem"
    )

    caminho = pontos[rota]

    caminho_completo = np.vstack([
        origem,
        caminho,
        origem
    ])

    ax.plot(
        caminho_completo[:, 0],
        caminho_completo[:, 1],
        caminho_completo[:, 2],
        color="green",
        linewidth=1
    )

    ax.set_title("Melhor rota encontrada pelo Algoritmo Genetico sem elitismo")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.legend()
    plt.tight_layout()
    plt.show()


def mostrar_convergencia(melhor, medio):
    plt.figure(figsize=(10, 5))

    plt.plot(melhor, label="Melhor custo")
    plt.plot(medio, label="Custo medio")

    plt.title("Convergencia do Algoritmo Genetico sem elitismo")
    plt.xlabel("Geracao")
    plt.ylabel("Distancia")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


def calcular_moda_geracoes(geracoes):
    if len(geracoes) == 0:
        return []

    frequencias = Counter(geracoes)
    maior_frequencia = max(frequencias.values())

    return sorted(
        geracao
        for geracao, frequencia in frequencias.items()
        if frequencia == maior_frequencia
    )


if __name__ == "__main__":
    origem, pontos = carregar_dados()

    print("Quantidade de pontos:", len(pontos))
    print("Ponto de origem:", origem)
   

    while True:
        try:
            distancia_aceitavel = float(
                input(
                    "\nInforme a distancia maxima considerada aceitavel: "
                )
            )
            if distancia_aceitavel <= 0:
                print("Informe um valor maior que zero.")
                continue
            break
        except ValueError:
            print("Digite um numero valido.")

    distancias = calcular_matriz_distancias(origem, pontos)

    melhores_execucoes = []
    geracoes_ate_meta = []

    print(f"\n===== {NUM_EXECUCOES} EXECUCOES INDEPENDENTES =====")
    print("Elitismo:", ELITISMO)

    for execucao in range(NUM_EXECUCOES):

        np.random.seed(SEED + execucao)

        resultado = algoritmo_genetico(
            distancias,
            distancia_aceitavel
        )

        melhores_execucoes.append(resultado)

        if resultado[5] is not None:
            geracoes_ate_meta.append(resultado[5])
            print(
                f"Execucao {execucao + 1}: meta atingida na "
                f"geracao {resultado[5]} "
                f"(distancia: {resultado[1]:.2f})"
            )
        else:
            print(
                f"Execucao {execucao + 1}: meta nao atingida "
                f"(melhor distancia: {resultado[1]:.2f})"
            )

    melhor_resultado = min(melhores_execucoes, key=lambda r: r[1])

    melhor_rota = melhor_resultado[0]
    melhor_custo = melhor_resultado[1]
    historico_melhor = melhor_resultado[2]
    historico_medio = melhor_resultado[3]

    print("\n===== RESULTADO FINAL =====")
    print("Melhor distancia entre as execucoes:", melhor_custo)
    print("Geracoes por execucao:", MAX_GERACOES)
    print("Elitismo:", ELITISMO)
    print("Quantidade de elites:", NUM_ELITES if ELITISMO else 0)
    print("Execucoes que atingiram a meta:", len(geracoes_ate_meta))
    print("Total de execucoes:", NUM_EXECUCOES)

    if geracoes_ate_meta:
        moda = calcular_moda_geracoes(geracoes_ate_meta)
        frequencias = Counter(geracoes_ate_meta)
        print("Moda das geracoes para atingir a meta:", moda)
        print(
            "Frequencia da moda:",
            frequencias[moda[0]],
            "de",
            len(geracoes_ate_meta),
            "execucoes que atingiram a meta"
        )
    else:
        print(
            "A meta nao foi atingida em nenhuma execucao. "
            "Nao foi possivel calcular a moda."
        )

    print("\nMelhor rota:")
    print(melhor_rota)

    print(
        "\nRota valida:",
        len(np.unique(melhor_rota)) == len(pontos)
        and len(melhor_rota) == len(pontos)
    )

    mostrar_rota(origem, pontos, melhor_rota)
    mostrar_convergencia(historico_melhor, historico_medio)
