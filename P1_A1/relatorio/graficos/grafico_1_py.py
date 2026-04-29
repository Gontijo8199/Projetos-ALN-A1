import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("csv/python_benchmark_tridiag_28971.csv")

plt.figure(figsize=(8, 5))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
labels = ['Ingênuo', 'Vetorizado', 'Thomas', 'Numpy']

t1 = df['t1_mean']
s1 = df['t1_std']
t2 = df['t2_mean']
s2 = df['t2_std']
t3 = df['t3_mean']
s3 = df['t3_std']
t4 = df['t4_mean']
s4 = df['t4_std']
n = df['n']

means = [t1, t2, t3, t4]
stds = [s1, s2, s3, s4]

for i in range(4):
    plt.loglog(n, means[i], color=colors[i], linewidth=2, label=labels[i])
    plt.fill_between(n, means[i] - stds[i], means[i] + stds[i], color=colors[i], alpha=0.15)

plt.title('Q2 - Py Tridiag (Média +- STD)', fontsize=14, loc='left', fontweight='bold')
plt.xlabel('Tamanho n', fontsize=11)
plt.ylabel('Tempo de Execução (s)', fontsize=11)
plt.legend(frameon=False, loc='upper left')

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(False)

plt.tight_layout()
plt.show()