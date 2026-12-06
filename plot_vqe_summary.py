from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
layers = np.array([1, 2, 3, 4])
mean_2000 = [1.531907778, 1.503113979, 0.727651545, 0.649153502]
sd_2000 = [2.97e-12, 0.031765133, 0.412409618, 0.450157484]
mean_10000 = [1.531908, 1.482519, 0.717447, 0.339141]
sd_10000 = [0.0, 0.040159, 0.414843, 0.037823]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                     'axes.labelsize': 15, 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(11, 6.5), facecolor='white')
fig.subplots_adjust(left=0.12, right=0.96, bottom=0.22, top=0.80)
fig.text(0.12, 0.93, 'Circuit depth and optimization budget',
         fontsize=23, fontweight='bold', color='#15283F')
fig.text(0.12, 0.875, 'Six-spin Heisenberg model on a 2 × 3 grid',
         fontsize=15, color='#526174')

for shift, means, sds, color, marker, label in [
    (-0.035, mean_2000, sd_2000, '#3574B9', 'o', '2,000 evaluations maximum'),
    (0.035, mean_10000, sd_10000, '#D26727', 's', '10,000 evaluations maximum'),
]:
    ax.errorbar(layers + shift, means, yerr=sds, fmt=marker+'-',
                color=color, linewidth=2.2, markersize=7, capsize=5,
                elinewidth=1.6, capthick=1.6, label=label)

ax.set_xlabel('Ansatz layers', labelpad=10)
ax.set_ylabel(r'Mean energy error $(E_{\mathrm{VQE}}-E_0)/J$', labelpad=12)
ax.set_xticks(layers)
ax.set_xlim(0.75, 4.25)
ax.set_ylim(0, 1.8)
ax.set_yticks(np.arange(0, 1.81, 0.3))
ax.grid(axis='y', color='#DFE4EB', linewidth=0.8)
ax.set_axisbelow(True)
for side in ['top', 'right']:
    ax.spines[side].set_visible(False)
for side in ['bottom', 'left']:
    ax.spines[side].set_color('#A1ACB8')
ax.legend(loc='upper right', frameon=False, fontsize=11)
fig.text(0.12, 0.085, 'Points: mean of five seeds (42–46). Error bars: ±1 sample standard deviation.',
         fontsize=11, color='#526174')
fig.text(0.12, 0.045, 'Ideal statevector simulation; COBYLA. Horizontal offsets separate overlapping error bars.',
         fontsize=10, color='#526174')
for ext in ['png', 'svg']:
    path = out / f'VQE_Depth_Budget_Comparison.{ext}'
    fig.savefig(path, dpi=240, facecolor='white')
    print(path)
plt.close(fig)
