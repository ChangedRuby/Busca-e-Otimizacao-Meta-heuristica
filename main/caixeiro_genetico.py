
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter


ARQUIVO = Path(__file__).resolve().parent.parent / "docs" / "CaixeiroGruposGA.csv"

TAMANHO_POPULACAO = 100
MAX_GERACOES = 1000

TAMANHO_TORNEIO = 3
TAXA_MUTACAO = 0.01

ELITISMO = True
NUM_ELITES = 2

SEMENTE = 42
NUM_EXECUCOES = 100

# Referência obtida em uma execução-piloto anterior, usada apenas como
# estimativa experimental do melhor custo conhecido (não é o ótimo provado).
DISTANCIA_REFERENCIA = 3350.9988292803864
ERRO_RELATIVO = 0.10
EPSILON = DISTANCIA_REFERENCIA * ERRO_RELATIVO
DISTANCIA_ACEITAVEL = DISTANCIA_REFERENCIA + EPSILON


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
    return float(np.sum(distancias[indices[:-1], indices[1:]]))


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
    corte1, corte2 = np.random.randint(tamanho, size=2)
    while corte1 == corte2:
        corte2 = np.random.randint(tamanho)
    if corte1 > corte2:
        corte1, corte2 = corte2, corte1

    def gerar_filho(p1, p2):
        filho = np.empty(tamanho, dtype=int)
        segmento = p1[corte1:corte2 + 1]
        filho[corte1:corte2 + 1] = segmento

        usados = np.zeros(tamanho, dtype=bool)
        usados[segmento] = True
        ordem_p2 = np.concatenate((p2[corte2 + 1:], p2[:corte2 + 1]))
        genes_restantes = ordem_p2[~usados[ordem_p2]]
        posicoes = np.concatenate((np.arange(corte2 + 1, tamanho), np.arange(0, corte1)))
        filho[posicoes] = genes_restantes
        return filho

    return gerar_filho(pai1, pai2), gerar_filho(pai2, pai1)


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

def calcular_custos_populacao(populacao, distancias):
    rotas = np.asarray(populacao, dtype=int)
    indices = np.concatenate((
        np.zeros((len(rotas), 1), dtype=int),
        rotas + 1,
        np.zeros((len(rotas), 1), dtype=int),
    ), axis=1)
    return np.sum(distancias[indices[:, :-1], indices[:, 1:]], axis=1)


def algoritmo_genetico(distancias, distancia_aceitavel):
    numero_pontos = len(distancias) - 1
    populacao = criar_populacao(TAMANHO_POPULACAO, numero_pontos)

    melhor_rota = None
    melhor_custo = float("inf")
    historico_melhor = []
    historico_medio = []
    geracao_atingimento = None

    for geracao in range(MAX_GERACOES):
        custos = calcular_custos_populacao(populacao, distancias)

        indice_melhor = np.argmin(custos)
        if custos[indice_melhor] < melhor_custo:
            melhor_custo = custos[indice_melhor]
            melhor_rota = populacao[indice_melhor].copy()

        historico_melhor.append(melhor_custo)
        historico_medio.append(float(np.mean(custos)))

        # Para imediatamente quando a melhor solução atinge o limite aceitável.
        if melhor_custo <= distancia_aceitavel:
            geracao_atingimento = geracao + 1
            break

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

    geracoes_executadas = len(historico_melhor)
    return (
        melhor_rota,
        melhor_custo,
        historico_melhor,
        historico_medio,
        geracoes_executadas,
        geracao_atingimento,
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
    sufixo = "com_elitismo" if ELITISMO else "sem_elitismo"
    plt.savefig(f"melhor_rota_{sufixo}.png", dpi=300, bbox_inches="tight")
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
    sufixo = "com_elitismo" if ELITISMO else "sem_elitismo"
    plt.savefig(f"convergencia_{sufixo}.png", dpi=300, bbox_inches="tight")
    plt.show()


def calcular_moda_geracoes(geracoes):
    if not geracoes:
        return [], 0
    frequencias = Counter(geracoes)
    maior_frequencia = max(frequencias.values())
    modas = sorted(g for g, f in frequencias.items() if f == maior_frequencia)
    return modas, maior_frequencia


if __name__ == "__main__":
    origem, pontos = carregar_dados()
    print("Quantidade de pontos:", len(pontos))
    print("Ponto de origem:", origem)
    print("Arquivo utilizado:", ARQUIVO)
    print(f"Referência experimental: {DISTANCIA_REFERENCIA:.2f}")
    print(f"Erro relativo adotado: {ERRO_RELATIVO:.0%}")
    print(f"Epsilon: {EPSILON:.2f}")
    print(f"Distância aceitável: {DISTANCIA_ACEITAVEL:.2f}")

    distancias = calcular_matriz_distancias(origem, pontos)
    resultados = []
    geracoes_ate_meta = []

    print(f"\n===== {NUM_EXECUCOES} EXECUÇÕES INDEPENDENTES =====")
    print("Elitismo:", ELITISMO)

    for execucao in range(NUM_EXECUCOES):
        semente_execucao = SEMENTE + execucao
        np.random.seed(semente_execucao)
        resultado = algoritmo_genetico(distancias, DISTANCIA_ACEITAVEL)
        resultados.append(resultado)

        if resultado[5] is not None:
            geracoes_ate_meta.append(resultado[5])
            print(
                f"Execução {execucao + 1:03d} (seed {semente_execucao}): "
                f"meta atingida na geração {resultado[5]} "
                f"(distância: {resultado[1]:.2f})"
            )
        else:
            print(
                f"Execução {execucao + 1:03d} (seed {semente_execucao}): "
                f"meta não atingida; parou na geração {resultado[4]} "
                f"(melhor distância: {resultado[1]:.2f})"
            )

    melhor_resultado = min(resultados, key=lambda r: r[1])
    melhor_rota, melhor_custo = melhor_resultado[0], melhor_resultado[1]
    historico_melhor, historico_medio = melhor_resultado[2], melhor_resultado[3]

    print("\n===== RESULTADO FINAL =====")
    print(f"Melhor distância entre as execuções: {melhor_custo:.8f}")
    print("Gerações executadas na melhor execução:", melhor_resultado[4])
    print("Elitismo:", ELITISMO)
    print("Quantidade de elites:", NUM_ELITES if ELITISMO else 0)
    print("Execuções que atingiram a meta:", len(geracoes_ate_meta))
    print("Total de execuções:", NUM_EXECUCOES)

    modas, frequencia = calcular_moda_geracoes(geracoes_ate_meta)
    if modas:
        print("Moda(s) das gerações para atingir a meta:", modas)
        print(f"Frequência da moda: {frequencia} de {len(geracoes_ate_meta)} execuções que atingiram a meta")
    else:
        print("A meta não foi atingida; não há moda para calcular.")

    print("\nMelhor rota:")
    print(melhor_rota)
    print("\nRota válida:", len(np.unique(melhor_rota)) == len(pontos) and len(melhor_rota) == len(pontos))

    mostrar_rota(origem, pontos, melhor_rota)
    mostrar_convergencia(historico_melhor, historico_medio)
