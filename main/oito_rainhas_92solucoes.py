import numpy as np
import time

from oito_rainhas_SA import tempera_simulada


max_it = 10000
T = 10
alpha = 0.993


inicio = time.perf_counter()

solucoes = set()
num_execucoes = 0
total_it = 0

while len(solucoes) < 92:

    x_opt, f_opt, hist, it = tempera_simulada(max_it, T, alpha)

    num_execucoes += 1
    total_it += it

    if f_opt == 28:
        if tuple(x_opt) not in solucoes:
            solucoes.add(tuple(int(v) for v in x_opt))
            print("Solucoes encontradas:", len(solucoes))

tempo_total = time.perf_counter() - inicio


print("\nResultado final:")
print("Solucoes encontradas:", len(solucoes))
print("Numero de execucoes:", num_execucoes)
print("Total de iteracoes:", total_it)
print("Tempo total:", tempo_total)
print("Media de iteracoes por execucao:", total_it/num_execucoes)

print("\nAs 92 solucoes:")

for solucao in sorted(solucoes):
    print(solucao)
