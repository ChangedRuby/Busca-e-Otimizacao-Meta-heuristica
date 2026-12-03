import csv
import os
import statistics
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def funcao1(x1, x2):
    return x1**2 + x2**2

def funcao2(x1, x2):
    return np.exp(-(x1**2 + x2**2)) + 2*np.exp(-((x1-1.7)**2 + (x2-1.7)**2))

def funcao3(x1, x2):
    return (-20*np.exp(-0.2*np.sqrt(0.5*(x1**2 + x2**2)))
            - np.exp(0.5*(np.cos(2*np.pi*x1) + np.cos(2*np.pi*x2))) + 20 + np.e)

def funcao4(x1, x2):
    return (x1**2 - 10*np.cos(2*np.pi*x1) + 10) + (x2**2 - 10*np.cos(2*np.pi*x2) + 10)

def funcao5(x1, x2):
    return x1*np.cos(x1)/20 + 2*np.exp(-x1**2 - (x2-1)**2) + 0.01*x1*x2

def funcao6(x1, x2):
    return x1*np.sin(4*np.pi*x1) - x2*np.sin(4*np.pi*x2 + np.pi) + 1

# (função, limite inferior [x1, x2], limite superior [x1, x2], maximizar?)
PROBLEMAS = [
    (funcao1, [-100, -100], [100, 100], False),
    (funcao2, [-2, -2], [4, 5], True),
    (funcao3, [-8, -8], [8, 8], False),
    (funcao4, [-5.12, -5.12], [5.12, 5.12], False),
    (funcao5, [-10, -10], [10, 10], True),
    (funcao6, [-1, -1], [3, 3], True),
]

def hill_climbing(f, min, max, maximizar, N, epsilon, max_epoch, tol, show_steps=False, showPlot=True):
    min, max = np.array(min, dtype=float), np.array(max, dtype=float)

    if showPlot:
        fig = plt.figure()
        x1 = np.linspace(min[0], max[0], 50)
        x2 = np.linspace(min[1], max[1], 50)
        X, Y = np.meshgrid(x1, x2)
        Z = f(X, Y)
        ax = fig.add_subplot(projection='3d')
        ax.computed_zorder = False
        ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.6, zorder=1)

    # começa no limite inferior do domínio
    x_best = min.copy()
    f_best = f(x_best[0], x_best[1])
    caminho = [x_best]
    historico_f_best = [f_best]  # f_best ao final de cada época, para o gráfico de evolução
    qtd_epocas_sem_melhoria = 0
    pontos = None
    for i in range(max_epoch):
        # vizinho y satisfaz |x_best - y| <= epsilon
        candidatos = x_best + np.random.uniform(-epsilon, epsilon, size=(N, 2))
        candidatos = np.clip(candidatos, min, max)  # restrição do tipo caixa
        melhoria = False
        for candidato in candidatos:
            f_candidato = f(candidato[0], candidato[1])
            if maximizar:
                melhor = f_candidato > f_best
            else:
                melhor = f_candidato < f_best

            if melhor:
                x_best = candidato
                f_best = f_candidato
                melhoria = True
                caminho.append(candidato)

        historico_f_best.append(f_best)

        if melhoria:
            qtd_epocas_sem_melhoria = 0
        else:
            qtd_epocas_sem_melhoria += 1
            if qtd_epocas_sem_melhoria >= tol:
                break

        if showPlot and show_steps:
            if pontos is not None:
                pontos.remove()
            pontos = ax.scatter(candidatos[:,0], candidatos[:,1], f(candidatos[:,0], candidatos[:,1]),
                                color='orange', s=40, edgecolor='k', depthshade=False, zorder=10)
            ax.set_title(f'Hill Climbing | Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
            plt.pause(0.01)

    if showPlot:
        caminho = np.array(caminho)
        ax.plot(caminho[:,0], caminho[:,1], f(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)
        ax.scatter(x_best[0], x_best[1], f_best, color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'Hill Climbing | f_best = {f_best:.4f}')

        plt.figure()
        plt.plot(historico_f_best, color='blue')
        plt.xlabel('Época')
        plt.ylabel('f_best')
        plt.title('Hill Climbing | Evolução de f_best')
        plt.grid(True)

    return x_best, f_best

def busca_aleatoria_local(f, min, max, maximizar, N, sigma, max_epoch, tol, show_steps=False, showPlot=True):
    min, max = np.array(min, dtype=float), np.array(max, dtype=float)

    if showPlot:
        fig = plt.figure()
        x1 = np.linspace(min[0], max[0], 50)
        x2 = np.linspace(min[1], max[1], 50)
        X, Y = np.meshgrid(x1, x2)
        Z = f(X, Y)
        ax = fig.add_subplot(projection='3d')
        ax.computed_zorder = False
        ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.6, zorder=1)

    x_best = np.random.uniform(min, max)
    f_best = f(x_best[0], x_best[1])
    caminho = [x_best]
    historico_f_best = [f_best]  # f_best ao final de cada época, para o gráfico de evolução
    qtd_epocas_sem_melhoria = 0
    pontos = None
    for i in range(max_epoch):
        # perturbação gaussiana em torno de x_best
        candidatos = x_best + np.random.normal(0, sigma, size=(N, 2))
        candidatos = np.clip(candidatos, min, max)
        melhoria = False
        for candidato in candidatos:
            f_candidato = f(candidato[0], candidato[1])
            if maximizar:
                melhor = f_candidato > f_best
            else:
                melhor = f_candidato < f_best

            if melhor:
                x_best = candidato
                f_best = f_candidato
                melhoria = True
                caminho.append(candidato)
                # ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]), color='blue', s=40, edgecolor='k',
                #            depthshade=False, zorder=10)

        historico_f_best.append(f_best)

        if melhoria:
            qtd_epocas_sem_melhoria = 0
        else:
            qtd_epocas_sem_melhoria += 1
            if qtd_epocas_sem_melhoria >= tol:
                break

        if showPlot and show_steps:
            if pontos is not None:
                pontos.remove()
            pontos = ax.scatter(candidatos[:,0], candidatos[:,1], f(candidatos[:,0], candidatos[:,1]),
                                color='orange', s=40, edgecolor='k', depthshade=False, zorder=10)
            ax.set_title(f'Busca Local Aleatória | Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
            plt.pause(0.01)

    if showPlot:
        caminho = np.array(caminho)
        ax.plot(caminho[:,0], caminho[:,1], f(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)
        ax.scatter(x_best[0], x_best[1], f_best, color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'Busca Local Aleatória | f_best = {f_best:.4f}')

        plt.figure()
        plt.plot(historico_f_best, color='blue')
        plt.xlabel('Época')
        plt.ylabel('f_best')
        plt.title('Busca Local Aleatória | Evolução de f_best')
        plt.grid(True)

    return x_best, f_best

def busca_aleatoria_global(f, min, max, maximizar, N, max_epoch, tol, show_steps=False, showPlot=True):
    min, max = np.array(min, dtype=float), np.array(max, dtype=float)

    if showPlot:
        fig = plt.figure()
        x1 = np.linspace(min[0], max[0], 50)
        x2 = np.linspace(min[1], max[1], 50)
        X, Y = np.meshgrid(x1, x2)
        Z = f(X, Y)
        ax = fig.add_subplot(projection='3d')
        ax.computed_zorder = False
        ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.6, zorder=1)

    x_best = np.random.uniform(min, max)
    f_best = f(x_best[0], x_best[1])
    caminho = [x_best]
    historico_f_best = [f_best]  # f_best ao final de cada época, para o gráfico de evolução
    qtd_epocas_sem_melhoria = 0
    pontos = None
    for i in range(max_epoch):
        # candidatos uniformes em todo o domínio
        candidatos = np.random.uniform(min, max, size=(N, 2))
        candidatos = np.clip(candidatos, min, max)  # restrição do tipo caixa
        melhoria = False
        for candidato in candidatos:
            f_candidato = f(candidato[0], candidato[1])
            if maximizar:
                melhor = f_candidato > f_best
            else:
                melhor = f_candidato < f_best

            if melhor:
                x_best = candidato
                f_best = f_candidato
                melhoria = True
                caminho.append(candidato)

        historico_f_best.append(f_best)

        if melhoria:
            qtd_epocas_sem_melhoria = 0
        else:
            qtd_epocas_sem_melhoria += 1
            if qtd_epocas_sem_melhoria >= tol:
                break

        if showPlot and show_steps:
            if pontos is not None:
                pontos.remove()
            pontos = ax.scatter(candidatos[:,0], candidatos[:,1], f(candidatos[:,0], candidatos[:,1]),
                                color='orange', s=40, edgecolor='k', depthshade=False, zorder=10)
            ax.set_title(f'Busca Global Aleatória | Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
            plt.pause(0.01)

    if showPlot:
        caminho = np.array(caminho)
        ax.plot(caminho[:,0], caminho[:,1], f(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)
        ax.scatter(x_best[0], x_best[1], f_best, color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'Busca Global Aleatória | f_best = {f_best:.4f}')

        plt.figure()
        plt.plot(historico_f_best, color='blue')
        plt.xlabel('Época')
        plt.ylabel('f_best')
        plt.title('Busca Global Aleatória | Evolução de f_best')
        plt.grid(True)

    return x_best, f_best

def salvar_graficos(pasta_algoritmo, numero_funcao):
    pasta = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'graficos', pasta_algoritmo)
    os.makedirs(pasta, exist_ok=True)
    figuras = plt.get_fignums()
    plt.figure(figuras[0]).savefig(os.path.join(pasta, f'funcao{numero_funcao}_superficie.png'))
    plt.figure(figuras[1]).savefig(os.path.join(pasta, f'funcao{numero_funcao}_evolucao.png'))
    plt.close('all')

def main():
    N = 10
    max_epoch = 1000
    tol = 100
    epsilon = 1.0
    sigma = 0.5
    show_steps = False
    showPlot = False
    R = 100
    todas_rodadas = []

    np.random.seed(42)
    print('Hill Climbing')
    modas_hill_climbing = []
    for i, (f, min, max, maximizar) in enumerate(PROBLEMAS):
        f_rodadas = []
        for r in range(R):
            mostrar_grafico = showPlot and r == 0  # gráficos só da primeira rodada
            x_best, f_best = hill_climbing(f, min, max, maximizar, N, epsilon, max_epoch, tol, show_steps, mostrar_grafico)
            if mostrar_grafico:
                salvar_graficos('hill_climbing', i+1)
            f_rodadas.append(float(f_best))
            todas_rodadas.append(['Hill Climbing', f'funcao{i+1}', r+1, f'{f_best:.4f}'])
        f_arredondados = [round(valor, 4) for valor in f_rodadas]  # arredonda só para calcular a moda
        moda = statistics.mode(f_arredondados)
        modas_hill_climbing.append(moda)
        print(f'  funcao{i+1}: moda = {moda:.4f} ({f_arredondados.count(moda)}/{R} rodadas)')

    np.random.seed(42)
    print('Busca Local Aleatória')
    modas_busca_local = []
    for i, (f, min, max, maximizar) in enumerate(PROBLEMAS):
        f_rodadas = []
        for r in range(R):
            mostrar_grafico = showPlot and r == 0  # gráficos só da primeira rodada
            x_best, f_best = busca_aleatoria_local(f, min, max, maximizar, N, sigma, max_epoch, tol, show_steps, mostrar_grafico)
            if mostrar_grafico:
                salvar_graficos('busca_local_aleatoria', i+1)
            f_rodadas.append(float(f_best))
            todas_rodadas.append(['Busca Local Aleatória', f'funcao{i+1}', r+1, f'{f_best:.4f}'])
        f_arredondados = [round(valor, 4) for valor in f_rodadas]  # arredonda só para calcular a moda
        moda = statistics.mode(f_arredondados)
        modas_busca_local.append(moda)
        print(f'  funcao{i+1}: moda = {moda:.4f} ({f_arredondados.count(moda)}/{R} rodadas)')

    np.random.seed(42)
    print('Busca Global Aleatória')
    modas_busca_global = []
    for i, (f, min, max, maximizar) in enumerate(PROBLEMAS):
        f_rodadas = []
        for r in range(R):
            mostrar_grafico = showPlot and r == 0  # gráficos só da primeira rodada
            x_best, f_best = busca_aleatoria_global(f, min, max, maximizar, N, max_epoch, tol, show_steps, mostrar_grafico)
            if mostrar_grafico:
                salvar_graficos('busca_global_aleatoria', i+1)
            f_rodadas.append(float(f_best))
            todas_rodadas.append(['Busca Global Aleatória', f'funcao{i+1}', r+1, f'{f_best:.4f}'])
        f_arredondados = [round(valor, 4) for valor in f_rodadas]  # arredonda só para calcular a moda
        moda = statistics.mode(f_arredondados)
        modas_busca_global.append(moda)
        print(f'  funcao{i+1}: moda = {moda:.4f} ({f_arredondados.count(moda)}/{R} rodadas)')

    caminho_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tabela_moda.csv')
    with open(caminho_csv, 'w', newline='', encoding='utf-8') as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(['Funcao', 'Hill Climbing', 'Busca Local Aleatória', 'Busca Global Aleatória'])
        for i in range(len(PROBLEMAS)):
            escritor.writerow([f'funcao{i+1}', f'{modas_hill_climbing[i]:.4f}', f'{modas_busca_local[i]:.4f}', f'{modas_busca_global[i]:.4f}'])
    print(f'Tabela salva em {caminho_csv}')

    caminho_rodadas = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rodadas.csv')
    with open(caminho_rodadas, 'w', newline='', encoding='utf-8') as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(['Algoritmo', 'Funcao', 'Rodada', 'f_best'])
        for linha in todas_rodadas:
            escritor.writerow(linha)
    print(f'Rodadas salvas em {caminho_rodadas}')

    plt.show()

if __name__ == '__main__':
    main()
