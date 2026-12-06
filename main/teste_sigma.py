import csv
import os
import statistics
import numpy as np
from parte1 import PROBLEMAS, busca_aleatoria_local

def main():
    N = 10
    max_epoch = 1000
    tol = 100
    R = 100
    sigmas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    linhas_csv = []

    for sigma in sigmas:
        np.random.seed(42)
        print(f'sigma = {sigma}')
        for i, (f, min, max, maximizar) in enumerate(PROBLEMAS):
            f_rodadas = []
            for r in range(R):
                x_best, f_best = busca_aleatoria_local(f, min, max, maximizar, N, sigma, max_epoch, tol, False, False)
                f_rodadas.append(float(f_best))
            f_arredondados = [round(valor, 4) for valor in f_rodadas]
            moda = statistics.mode(f_arredondados)
            frequencia = f_arredondados.count(moda)
            print(f'  funcao{i+1}: moda = {moda:.4f} ({frequencia}/{R} rodadas)')
            linhas_csv.append([sigma, f'funcao{i+1}', f'{moda:.4f}', frequencia])

    caminho_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'teste_sigma.csv')
    with open(caminho_csv, 'w', newline='', encoding='utf-8') as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(['Sigma', 'Funcao', 'Moda', 'Frequencia'])
        for linha in linhas_csv:
            escritor.writerow(linha)
    print(f'Resultados salvos em {caminho_csv}')

if __name__ == '__main__':
    main()
