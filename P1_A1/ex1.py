import numpy as np
import pandas as pd
#import matplotlib as plt
#import seaborn as sns
import time
import sys
import functools
from typing import List, Dict, Any, Callable




# QUESTÃO 1)

# b) decorador para medir tempo de execução da função (benchmarking)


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


# a)

@tempo_de_execucao(n_runs=n_runs)
def mat_prod(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    
    # verificações antes do fluxo
    # existe AB?
    if not A.shape[1] == B.shape[0]:
        raise ValueError("Dimensões Incompatíveis")
    
    # matrix vazia?
    if A.size == 0 or B.size == 0:
        raise ValueError("Matriz Vazia")

    m, n = A.shape
    n, p  = B.shape
    
    C = np.zeros((m, p))


    # loop de definição dos C_{i,j}
    for i in range(m): # para cada linha de A
        for j in range(p): # para cada coluna de b
            for k in range(n): # e para todo elemento nesses vetores respectivos
                C[i][j] += A[i][k] * B[k][j] # produto interno 
                # C_i_j = Sum_i=1,j=1^{m, p} <a_i; , b_;j>
                # ==> C_i_j = Sum_i=1,j=1^{m, p} Sum_k=1^{n} a_i_k * b_k_j
                # note, não é uma operação vetorizada
    return C

# c)
@tempo_de_execucao(n_runs=n_runs)
def mat_prod_dot(A: np.ndarray, B: np.ndarray) -> np.ndarray:

    if A.size == 0 or B.size == 0:
        raise ValueError("Matriz Vazia")
    
    if not A.shape[1] == B.shape[0]:
        raise ValueError("Dimensões Incompatíveis")
    
    m, n = A.shape
    n, p  = B.shape

    C = np.zeros((m, p))
    
    for i in range(m):
        for j in range(p):
            C[i,j] = np.dot(A[i,:], B[:, j])
            # C_i_j = Sum_i=1,j=1^{m, p} <a_i; , b_;j>
            # note, é uma operação vetorizada

    return C

@tempo_de_execucao(n_runs=n_runs)
def mat_prod_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B # multiplicação de matrix do numpy




def benchmark_matrix(m: int, n: int, p: int, methods: Dict[str, Callable]) -> List[Dict[str, Any]]:
    results = []
    
    # gerar matrizes aleatorias para o teste
    A = np.random.rand(m, n)
    B = np.random.rand(n, p)
    
    for name, func in methods.items():

        try:
            duration, std_duration, _ = func(A, B)

        except Exception as e:
            duration = None
            std_duration = None
            print(f"Erro em {name}: {e}")
            
        results.append({
            "m": m, "n": n, "p": p,
            "method": name,
            "time_sec": duration,
            "time_std": std_duration,
            "n_run": n_runs
        })

        
    return results

def driver_questao_1(i_have_time: bool = False) -> pd.DataFrame:

    global n_runs

    methods = {
        "Naive": mat_prod,
        "Dot": mat_prod_dot,
        "NumPy": mat_prod_np
    }

    if i_have_time:
        n_runs = 5
    
        

    all_results = []

    try:

        print("\nCaso 1: m = n = p\n")

        square_sizes = [2,4,8,16,32,64,128,256,512,1024]

        m_values = [128,256,512,1024]

        n_values = [128,256,512,1024]

        for s in square_sizes:
            x = benchmark_matrix(s, s, s, methods)
            all_results.extend(x)
            print(pd.DataFrame(x))

        print("\nCaso 2: m >> n\n")
        
        n_fixo = 64
        p_fixo = 64


        for m in m_values:
            x = benchmark_matrix(m, n_fixo, p_fixo, methods)
            all_results.extend(x)
            print(pd.DataFrame(x))

        print("\nCaso 3: m << n\n")

        m_fixo = 64
        p_fixo = 64


        for n in n_values:
            x = benchmark_matrix(m_fixo, n, p_fixo, methods)
            all_results.extend(x)
            print(pd.DataFrame(x))

    except KeyboardInterrupt:
        print("\nBenchmark interrompido pelo usuário. Salvando resultados parciais...")
        
    
    except Exception as e:
        print(f"\nErro ({type(e).__name__}): {e}")

    finally:
        n_runs = 3 # não pode esquecer. default stage
        randint = np.random.randint(low=10000, high=100000)
        df = pd.DataFrame(all_results)
        df.to_csv(f"benchmark_matrix_results_{randint}.csv", index=False)
        print(f"Resultados salvos em benchmark_matrix_results_{randint}.csv")
        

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

    print("Questão 1)")
    driver_questao_1(i_have_time=i_have_time)

    end = time.perf_counter()
    tempo = end - start

    print(f"A main demora: {tempo:.6}s")

    
if __name__ == "__main__":
    main()