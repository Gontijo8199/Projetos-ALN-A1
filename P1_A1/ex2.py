import numpy as np
import pandas as pd
#import matplotlib as plt
#import seaborn as sns
import time
import sys
import functools



n_runs = 3

def tempo_de_execucao(n_runs: int):
    def decorator(funcao):

        @functools.wraps(funcao)
        def wrapper(*args, **kwargs):

            tempos = []
            result = None

            for _ in range(n_runs):
                start = time.perf_counter()
                result = funcao(*args, **kwargs)
                end = time.perf_counter()

                tempos.append(end - start)

            tempo_medio = np.mean(tempos)
            tempo_std = np.std(tempos)

            #print(
            #   f"Função {funcao.__name__} executada em "
            #   f"{tempo_medio:.6f}s ± {tempo_std:.6f} "
            #   f"(n={n_runs})"
            #)

            return tempo_medio, tempo_std, result

        return wrapper

    return decorator

# Questão 2)

def is_tridiagonal(T: np.ndarray) -> bool:
    m, n = T.shape

    for i in range(m):
        for j in range(n):
            if abs(i-j) > 1 and T[i,j] != 0:
                return False

    return True


# primeira implementação, eliminação gausianna (estamos operando em cima de zero reduntantemente)
@tempo_de_execucao(n_runs=n_runs)
def solve_tridiag_1(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    # aqui estamos assumindo umas coisas, primeira, A é uma tridiagonal
    # não so isso, A é uma tridiagonal invertivel
    
    if not is_tridiagonal(A):
        raise ValueError("Matriz não é tridiagonal")

    m, n = A.shape

    # eliminação para baixo
    for i in range(m-1): # da primeira ate a penultima linha de A
        piv = A[i, i] # defina o pivo

        for l in range(i+1, m): # para cada linha abaixo da linha i até a ultima
            coef = A[l, i] / piv # defina coef como o elemento i da linha l / piv 

            for j in range(n):
                A[l, j] = A[l, j] - coef * A[i, j] # Ll <- Ll - coef * Li 

            b[l] = b[l] - coef * b[i]

    # back substitution
    x = np.zeros(m)

    for i in range(m-1, -1, -1):
        soma = 0
        for j in range(i+1, m):
            soma += A[i, j] * x[j]

        x[i] = (b[i] - soma) / A[i, i]

    return x

# segunda implementação, eliminação gausianna (estamos operando em cima de zero redundantemente)
# mas dessa vez, com vetorizacao


@tempo_de_execucao(n_runs=n_runs)
def solve_tridiag_2(A: np.ndarray, b: np.ndarray) -> np.ndarray:

    if not is_tridiagonal(A):
        raise ValueError("Matriz não é tridiagonal")

    m, n = A.shape

    # eliminação para baixo
    for i in range(m-1): # para cada linha da primeira a penultima
        piv = A[i, i] # defina o pivo como elemento que vai ser usado no coef para eliminar a baixo

        for l in range(i+1, m): # para todos as linhas abaixo de i até a ultima linha
            coef = A[l, i] / piv
            A[l, :] -= coef * A[i, :]
            b[l] -= coef * b[i]

    # back substitution
    x = np.zeros(m)

    for i in range(m-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]

    return x

# terceira implementação, vamos operar em cima das tres diagonais, ao inves de toda a matriz
# ta na hora de vencer o numpy (hopefully)

@tempo_de_execucao(n_runs=n_runs)
def solve_tridiag_3(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    m, n = A.shape
    
    b = b.astype(float).copy()
    
    diag = np.zeros(m)
    diag_sup = np.zeros(m-1)
    diag_inf = np.zeros(m-1)
    
    # separação das diagonais
    for i in range(m):
        diag[i] = A[i][i]
        if i > 0:
            diag_inf[i-1] = A[i][i-1] 
        if i < m-1:
            diag_sup[i] = A[i, i+1] 

    # eliminação inferior
    for i in range(1, m):
        coef = diag_inf[i-1] / diag[i-1]
        
        diag[i] = diag[i] - coef * diag_sup[i-1]
        b[i] = b[i] - coef * b[i-1]


    # back substitution
    x = np.zeros(m)
    x[m-1] = b[m-1] / diag[m-1]

    for i in range(m - 2, -1, -1):
        x[i] = (b[i] - diag_sup[i] * x[i+1]) / diag[i]

    return x



@tempo_de_execucao(n_runs=n_runs)
def solve_tridiag_np(A:np.ndarray, b:np.ndarray) -> np.ndarray:
    return np.linalg.solve(A,b)

def tridiagonal(n: int) -> np.ndarray: # gerador de tridiagonais invertiveis

    a = np.arange(1, n)      # subdiagonal
    c = np.arange(1, n)      # superdiagonal

    b = np.zeros(n)
    b[0] = 2
    b[1:] = np.abs(a) + np.abs(c) + 1

    A = np.diag(b) + np.diag(a, -1) + np.diag(c, 1)

    return A



def driver_questao_2(i_have_time: bool = False) -> pd.DataFrame:
    
    global n_runs

    if i_have_time:
        n_runs = 5
        sizes = [2,4,8,16,32,64,128,256,512,1024]
    else:
        sizes = range(100, 600, 20)

    results = []


    try:
        for n in sizes:

            A = tridiagonal(n)
            b = np.random.rand(n)

            # solver 1 meu
            t1_mean, t1_std, x1 = solve_tridiag_1(A.copy(), b.copy())
            err1 = np.linalg.norm(A @ x1 - b)

            # solver 2 meu
            t2_mean, t2_std, x2 = solve_tridiag_2(A.copy(), b.copy())
            err2 = np.linalg.norm(A @ x2 - b)

            # solver 3 meu

            t3_mean, t3_std, x3 = solve_tridiag_3(A.copy(), b.copy())
            err3 = np.linalg.norm(A @ x3 - b)

            # numpy solver
            t4_mean, t4_std, x_np = solve_tridiag_np(A, b)
            err_np = np.linalg.norm(A @ x_np - b)

            x = {
                    "n": n,
                    "t1_mean": t1_mean,
                    "t1_std": t1_std,
                    "t2_mean": t2_mean,
                    "t2_std": t2_std,
                    "t3_mean": t3_mean,
                    "t3_std": t3_std,
                    "t4_mean": t4_mean,
                    "t4_std": t4_std,
                    "err1": err1,
                    "err2": err2,
                    "err3": err3,
                    "err_np": err_np,
                    "n_runs": n_runs
            }

            results.append(x)

            print(pd.DataFrame([x]))

    except Exception as e:
            print(f"Erro em n={n} | {type(e).__name__} : {e}")


    except KeyboardInterrupt:
            print("\nBenchmark interrompido pelo usuário. Salvando resultados parciais...")
        
    finally:
            n_runs = 3 # não pode esquecer. default stage
            randint = np.random.randint(low=10000, high=100000)
            df = pd.DataFrame(results)
            df.to_csv(f"benchmark_tridiag_{randint}.csv", index=False)
            print(f"Resultados salvos em benchmark_tridiag_{randint}.csv")


    return df


def main():

    i_have_time = False

    if len(sys.argv) > 1:
        arg = sys.argv[1]

        if arg == "1":
            i_have_time = True
        elif arg == "0":
            i_have_time = False
        else:
            raise ValueError("Argumento deve ser 0 (False) ou 1 (True)")
    
    print("\nCancele duas vezes para sair do programa, resultados exibidos serão salvos")
    print("Uso: python3 ex1.py 0 (para i_have_time=False) ou python3 ex1.py 1 (para i_have_time=True)\n")
    print(f"\n > i have time? {'yes' if i_have_time else 'no'}!!\n")
    start = time.perf_counter()

    print("Questão 2)")
    driver_questao_2(i_have_time=i_have_time)

    end = time.perf_counter()
    tempo = end - start

    print(f"A main demora: {tempo:.6}s")

if __name__ == "__main__":
    driver_questao_2(i_have_time=1)