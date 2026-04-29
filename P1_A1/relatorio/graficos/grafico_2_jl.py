import matplotlib.pyplot as plt
import pandas as pd


df = pd.read_csv("csv/julia_benchmark_matrix_results_17131.csv")
df = df[df['n'] == df['p']]
df = df[df['n'] == df['m']] # apenas quadradas

n_quad = df['n'].unique()

t_naive = df[df['method'] == "Naive"]['time_sec']
s_naive = df[df['method'] == "Naive"]['time_std']
t_dot = df[df['method'] == "Dot"]['time_sec']
s_dot =  df[df['method'] == "Dot"]['time_std']
t_numpy = df[df['method'] == "Native"]['time_sec']
s_numpy = df[df['method'] == "Native"]['time_std']

plt.figure(figsize=(8, 5))


plt.loglog(n_quad, t_naive, color='#1f77b4', linewidth=2.5, label='Ingênuo')
plt.fill_between(n_quad, t_naive - s_naive, t_naive + s_naive, color='#1f77b4', alpha=0.15)

plt.loglog(n_quad, t_dot, color='#ff7f0e', linewidth=2.5, label='Vetorizado')
plt.fill_between(n_quad, t_dot - s_dot, t_dot + s_dot, color='#ff7f0e', alpha=0.15)

plt.loglog(n_quad, t_numpy, color='#d62728', linewidth=2.5, label='Nativo')
plt.fill_between(n_quad, t_numpy - s_numpy, t_numpy + s_numpy, color='#d62728', alpha=0.15)

plt.title('Q1 - Jl MatProd (Quadradas)', fontsize=14, loc='left', fontweight='bold')
plt.xlabel('Tamanho n', fontsize=11)
plt.ylabel('Tempo de Execução (s)', fontsize=11)
plt.legend(frameon=False, loc='upper left')

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(False)

plt.tight_layout()
plt.show()