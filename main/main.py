import numpy as np
import matplotlib.pyplot as plt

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
            ax.set_title(f'LRS | Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
            plt.pause(0.01)

    if showPlot:
        caminho = np.array(caminho)
        ax.plot(caminho[:,0], caminho[:,1], f(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)
        ax.scatter(x_best[0], x_best[1], f_best, color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'LRS | f_best = {f_best:.4f}')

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
            ax.set_title(f'GRS | Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
            plt.pause(0.01)

    if showPlot:
        caminho = np.array(caminho)
        ax.plot(caminho[:,0], caminho[:,1], f(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)
        ax.scatter(x_best[0], x_best[1], f_best, color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'GRS | f_best = {f_best:.4f}')

    return x_best, f_best

def main():
    N = 10
    max_epoch = 1000
    tol = 100
    f, min, max, maximizar = PROBLEMAS[0]
    print('LRS:', busca_aleatoria_local(f, min, max, maximizar, N, 0.5, max_epoch, tol, False, True))
    print('GRS:', busca_aleatoria_global(f, min, max, maximizar, N, max_epoch, tol, False, True))
    print('HC: ', hill_climbing(f, min, max, maximizar, N, 0.1, max_epoch, tol, False, True))
    plt.show()

if __name__ == '__main__':
    main()
