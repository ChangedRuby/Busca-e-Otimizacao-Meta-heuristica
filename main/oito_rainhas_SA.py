import numpy as np
import matplotlib.pyplot as plt

np.random.seed(87897)

def h(x):
    s = 0
    for i in range(len(x)):
        for j in range(i+1, len(x)):
            if x[i] == x[j] or abs(x[i]-x[j]) == abs(i-j):
                s += 1
    return s

def f(x):
    return 28 - h(x)

def perturb(x):
    idx = np.random.randint(0, len(x))
    x_cand = np.copy(x)
    linhas = np.delete(np.arange(1,9), x[idx]-1)
    x_cand[idx] = np.random.choice(linhas)
    return x_cand

def tempera_simulada(max_it, T, alpha):
    x_atual = np.random.randint(1,9, size=8)
    f_atual = f(x_atual)

    x_opt = np.copy(x_atual)
    f_opt = f_atual

    hist = [f_opt]

    for i in range(max_it):

        if f_opt == 28:
            break

        x_cand = perturb(x_atual)
        f_cand = f(x_cand)

        if f_cand > f_atual or np.exp((f_cand-f_atual)/T) >= np.random.uniform(0,1):
            x_atual = x_cand
            f_atual = f_cand

        if f_atual > f_opt:
            f_opt = f_atual
            x_opt = np.copy(x_atual)

        T = T * alpha
        hist.append(f_opt)

    return x_opt, f_opt, hist, i+1


if __name__ == "__main__":

    max_it = 10000
    T = 10
    alpha = 0.993

    x_opt, f_opt, hist, it = tempera_simulada(max_it, T, alpha)

    print("Solucao:", x_opt)
    print("Funcao objetivo:", f_opt)
    print("Iteracoes:", it)

    fig = plt.figure(1)
    ax = fig.add_subplot(1,1,1)

    ax.scatter(np.arange(1,9), x_opt, s=180, marker='D', c='r')

    ax.set_xlim(0.5,8.5)
    ax.set_ylim(0.5,8.5)
    ax.set_xticks(np.arange(1,9))
    ax.set_yticks(np.arange(1,9))
    ax.invert_yaxis()
    ax.set_xlabel("Colunas")
    ax.set_ylabel("Linhas")
    ax.set_title("Problema das 8 rainhas")
    ax.grid()

    plt.figure(2)
    plt.plot(hist)
    plt.xlabel("Iteracoes")
    plt.ylabel("Funcao objetivo")
    plt.title("Evolucao da Tempera Simulada")

    plt.show()
