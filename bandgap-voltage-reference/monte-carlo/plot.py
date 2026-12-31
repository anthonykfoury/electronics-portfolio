"""Plot the 200 Monte Carlo runs in vref_vs_temperature.csv."""
import csv, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
TEMPS = list(range(-40, 126, 5))
with open(HERE / 'vref_vs_temperature.csv') as f:
    runs = [[1e3 * float(v) for v in row[1:]] for row in list(csv.reader(f))[1:]]
at27 = [r[13] + (r[14] - r[13]) * .4 for r in runs]
ppm = [1e6 * (max(r) - min(r)) / v / 165 for r, v in zip(runs, at27)]
B, INK, MUT = '#2a78d6', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.family': 'sans-serif', 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT,
                     'axes.edgecolor': '#c3c2b7', 'axes.titlelocation': 'left', 'axes.titlesize': 11})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), facecolor='#fcfcfb')
for r in runs: ax[0].plot(TEMPS, r, color=B, lw=.7, alpha=.3)
ax[0].set(title='VREF over temperature, 200 chips', xlabel='Temperature (°C)', ylabel='VREF (mV)', xlim=(-40, 125))
m, s = st.mean(at27), st.stdev(at27)
ax[1].hist(at27, bins=range(580, 618, 2), color=B, edgecolor='#fcfcfb', lw=1.5)
ax[1].axvline(m, color=INK, lw=1)
ax[1].set(title='VREF at 27 °C: mean %.1f mV, sigma %.1f mV' % (m, s), xlabel='VREF (mV)', ylabel='Chips')
ax[2].hist(ppm, bins=range(0, 80, 5), color=B, edgecolor='#fcfcfb', lw=1.5)
ax[2].axvline(st.median(ppm), color=INK, lw=1)
ax[2].set(title='Temperature drift: median %.0f ppm/°C' % st.median(ppm), xlabel='Drift, -40 to 125 °C (ppm/°C)', ylabel='Chips')
for a in ax:
    a.set_facecolor('#fcfcfb'); a.spines[['top', 'right']].set_visible(False); a.set_axisbelow(True); a.grid(axis='y', color='#e1e0d9', lw=.7)
fig.tight_layout(); fig.savefig(HERE / 'monte_carlo.png', dpi=130)
print('unique', len({tuple(r) for r in runs}), 'within 1%%: %d, 2%%: %d, 3%%: %d of 600 mV' % tuple(sum(abs(v - 600) <= k for v in at27) for k in (6, 12, 18)),
      'ppm<=25: %d, <=50: %d' % (sum(p <= 25 for p in ppm), sum(p <= 50 for p in ppm)), 'range all temps %.1f-%.1f' % (min(map(min, runs)), max(map(max, runs))))
