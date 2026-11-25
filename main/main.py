import numpy as np
import matplotlib.pyplot as plt

def funcao1(x1, x2):
    return x1**2+x2**2

def busca_aleatoria_global(min, max, N, max_epoch, tol, show_steps=False):
    fig = plt.figure()
    x = np.linspace(min, max, 50)
    X, Y  = np.meshgrid(x, x)
    Z = funcao1(X, Y)
    ax = fig.add_subplot(projection='3d')
    ax.computed_zorder = False
    ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.6, zorder=1)

    x_best = np.random.uniform(min, max, size=2)
    f_best = funcao1(x_best[0],x_best[1])
    ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]),
                            color='blue', s=40, edgecolor='k', depthshade=False, zorder=10)
    qtd_epocas_sem_melhoria = 0
    pontos = None
    for i in range(max_epoch):
        candidatos = np.random.uniform(min, max, size=(N, 2))
        melhoria = False
        for j, candidato in enumerate(candidatos):
            f_candidato = funcao1(candidato[0],candidato[1])
            if f_candidato < f_best:
                x_best = candidato
                f_best = f_candidato
                melhoria = True
                ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]), color='blue', s=40, edgecolor='k',
                           depthshade=False, zorder=10)

        if melhoria:
            qtd_epocas_sem_melhoria = 0
        else:
            qtd_epocas_sem_melhoria += 1
            if qtd_epocas_sem_melhoria > tol:
                break

        if show_steps:
            if pontos is not None:
                pontos.remove()
            pontos = ax.scatter(candidatos[:,0], candidatos[:,1], funcao1(candidatos[:,0], candidatos[:,1]),
                                color='orange', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
        if show_steps:
            plt.pause(0.01)

    ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]), color='red', s=40, edgecolor='k', depthshade=False, zorder=10)

    return x_best, f_best

def busca_aleatoria_local(min, max, N, sigma, max_epoch, tol, show_steps=False):
    fig = plt.figure()
    x = np.linspace(min, max, 50)
    X, Y  = np.meshgrid(x, x)
    Z = funcao1(X, Y)
    ax = fig.add_subplot(projection='3d')
    ax.computed_zorder = False
    ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.6, zorder=1)

    x_best = np.random.uniform(min, max, size=2)
    f_best = funcao1(x_best[0],x_best[1])
    ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]),
                            color='blue', s=40, edgecolor='k', depthshade=False, zorder=10)
    qtd_epocas_sem_melhoria = 0
    pontos = None
    caminho = [x_best]
    for i in range(max_epoch):
        candidatos = x_best + np.random.normal(0, sigma, size=(N, 2))
        candidatos = np.clip(candidatos, min, max)
        melhoria = False
        for j, candidato in enumerate(candidatos):
            f_candidato = funcao1(candidato[0],candidato[1])
            if f_candidato < f_best:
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
            if qtd_epocas_sem_melhoria > tol:
                break

        if show_steps:
            if pontos is not None:
                pontos.remove()
            pontos = ax.scatter(candidatos[:,0], candidatos[:,1], funcao1(candidatos[:,0], candidatos[:,1]),
                                color='orange', s=40, edgecolor='k', depthshade=False, zorder=10)
        ax.set_title(f'Época {i+1}/{max_epoch} | f_best = {f_best:.4f}')
        if show_steps:
            plt.pause(0.01)

    ax.scatter(x_best[0], x_best[1], funcao1(x_best[0], x_best[1]), color='red', s=40, edgecolor='k', depthshade=False, zorder=10)
    caminho = np.array(caminho)
    ax.plot(caminho[:,0], caminho[:,1], funcao1(caminho[:,0], caminho[:,1]), color='blue', linewidth=2, marker='o', markersize=2, zorder=10)

    return x_best, f_best

def main():
    min = -100
    max = 100
    N = 10
    max_epoch = 1000
    # busca_aleatoria_global(min, max, N, max_epoch, 100, True)
    busca_aleatoria_local(min, max, N, 5, max_epoch, 100, False)
    plt.show()

main()