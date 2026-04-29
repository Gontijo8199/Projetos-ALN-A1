import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("csv/python_benchmark_tridiag_28971.csv")

err1 = df['err1']
err2 = df['err2']
err3 = df['err3']
err_np = df['err_np']
n = df['n']

plt.figure(figsize=(8, 5))

plt.loglog(n, err1, color='#1f77b4', linewidth=4, alpha=0.3, label='Ingênuo')
plt.loglog(n, err2, color='#ff7f0e', linewidth=2.5, alpha=0.5, label='Vetorizado')
plt.loglog(n, err3, color='#2ca02c', linewidth=1.5, label='Thomas')
plt.loglog(n, err_np, color='#d62728', linewidth=1, linestyle='--', label='Numpy')

plt.title('Q2 - Py Resíduo Numérico', fontsize=14, loc='left', fontweight='bold')
plt.xlabel('Tamanho n', fontsize=11)
plt.ylabel('Erro $\|r\|_2$', fontsize=11)

plt.text(5, 1e-12, r'$\|r\|_2 = \|b - Ax\|_2$', fontsize=16, color='#333333', 
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

plt.legend(frameon=False, loc='lower right', fontsize=9)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(False)

plt.tight_layout()
plt.show()