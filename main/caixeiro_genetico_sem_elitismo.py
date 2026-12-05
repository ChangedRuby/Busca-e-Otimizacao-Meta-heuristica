
import numpy as np
import matplotlib.pyplot as plt


ARQUIVO = "C:/Users/USER/Downloads/Busca-e-Otimizacao-Meta-heuristica/docs/CaixeiroGruposGA.csv"

TAMANHO_POPULACAO = 100
MAX_GERACOES = 1000

TAMANHO_TORNEIO = 3
TAXA_MUTACAO = 0.01

ELITISMO = False
NUM_ELITES = 2

SEMENTE = 42

np.random.seed(SEMENTE)


def carregar_dados():
    dados = np.loadtxt(ARQUIVO, delimiter=",")

    coordenadas = dados[:, :3]
    regioes = dados[:, 3].astype(int)
    origem = coordenadas[regioes == 0]
    pontos = coordenadas[regioes != 0]

    if len(origem) != 1:
        raise ValueError("O arquivo deve possuir exatamente uma origem.")

    if len(pontos) != 160:
        raise ValueError("Era esperado encontrar 160 pontos.")

    for regiao in range(1, 5):
        quantidade = np.sum(regioes == regiao)

        if quantidade != 40:
            raise ValueError(
                f"A região {regiao} possui {quantidade} pontos, "
                "mas eram esperados 40."
            )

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
    custo = distancias[0, rota[0] + 1]

    for i in range(len(rota) - 1):
        custo += distancias[rota[i] + 1, rota[i + 1] + 1]

    custo += distancias[rota[-1] + 1, 0]

    return custo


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

def algoritmo_genetico(distancias):

    numero_pontos = len(distancias) - 1

    populacao = criar_populacao(
        TAMANHO_POPULACAO,
        numero_pontos
    )

    melhor_rota = None
    melhor_custo = float("inf")

    historico_melhor = []
    historico_medio = []

    geracao_final = 0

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

        geracao_final = geracao + 1

        nova_populacao = []

        if ELITISMO:
            melhores_indices = np.argsort(custos)[:NUM_ELITES]

            for indice in melhores_indices:
                nova_populacao.append(
                    populacao[indice].copy()
                )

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

        if (geracao + 1) % 100 == 0:
            print(
                f"Geração {geracao + 1}: "
                f"melhor distância = {melhor_custo:.2f}"
            )

    return (
        melhor_rota,
        melhor_custo,
        historico_melhor,
        historico_medio,
        geracao_final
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

    ax.set_title("Melhor rota encontrada pelo Algoritmo Genético")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.legend()
    plt.tight_layout()
    plt.show()


def mostrar_convergencia(melhor, medio):
    plt.figure(figsize=(10, 5))

    plt.plot(melhor, label="Melhor custo")
    plt.plot(medio, label="Custo médio")

    plt.title("Convergência do Algoritmo Genético")
    plt.xlabel("Geração")
    plt.ylabel("Distância")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    origem, pontos = carregar_dados()

    print("Quantidade de pontos:", len(pontos))
    print("Ponto de origem:", origem)

    distancias = calcular_matriz_distancias(
        origem,
        pontos
    )

    resultado = algoritmo_genetico(distancias)

    melhor_rota = resultado[0]
    melhor_custo = resultado[1]
    historico_melhor = resultado[2]
    historico_medio = resultado[3]
    geracoes = resultado[4]

    print("\n===== RESULTADO FINAL =====")
    print("Melhor distância:", melhor_custo)
    print("Gerações executadas:", geracoes)
    print("Elitismo:", ELITISMO)
    print("Quantidade de elites:", NUM_ELITES if ELITISMO else 0)

    print("\nMelhor rota:")
    print(melhor_rota)

    print(
        "\nRota válida:",
        len(np.unique(melhor_rota)) == len(pontos)
    )

    mostrar_rota(origem, pontos, melhor_rota)

    mostrar_convergencia(
        historico_melhor,
        historico_medio
    )
