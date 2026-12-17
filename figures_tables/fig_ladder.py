"""fig_ladder.py -- Figure 4: class report of the four data sets (interval at each dyadic spacing, adjusted p-values at the ends).
Run from figures_tables/ after analysis/data_analysis.py. Writes ../output/figures/fig_ladder.pdf"""
import os, json, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmsans10-*.otf') + glob.glob('/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf'):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Latin Modern Sans', 'DejaVu Sans'], 'font.size': 8.5, 'svg.fonttype': 'path', 'pdf.fonttype': 42})
INK, NAVY, GRID, ORANGE = '#1a2332', '#1f3a6e', '#d9dde3', '#d9622b'
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'output', 'figures'); os.makedirs(OUT, exist_ok=True)
D = json.load(open(os.path.join(HERE, '..', 'output', 'data_results.json')))
CLS = ['Outside\nsign-change', 'Sign-change', 'Chebyshev', 'Oscillatory']
fmt = lambda p: '<.001' if p < 0.001 else (f'{p:.3f}'[1:] if p < 0.01 else f'{p:.2f}'[1:])
def lab(d, q):
    if d['name'] in ('NHANES', 'Glucose'):
        s = q['spacing']; return f'{int(s * 60)} min' if s < 1 else f'{s:g} h'
    if d['name'] == 'Bundesbank': return f"{q['spacing']:g} y"
    return f"{q['lag']}"
xl = {'NHANES': 'Spacing', 'Glucose': 'Spacing', 'Bundesbank': 'Spacing', 'Federal Reserve': 'Spacing (maturity steps)'}
fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.0), sharey=True, gridspec_kw=dict(width_ratios=[5, 6, 5, 4]))
for col, d in enumerate(D):
    for row, k in enumerate((2, 3)):
        ax = axes[row, col]; rows = d[f'k{k}']['rows']
        for y in range(4): ax.axhline(y, color=GRID, lw=0.8, zorder=0)
        for x, q in enumerate(rows):
            lo, hi = q['interval']; a = q['adj']
            ax.plot([x, x], [lo, hi], color=NAVY, lw=4, solid_capstyle='round', zorder=2, alpha=0.9)
            ax.plot(x, lo, 'o', ms=5, mfc=NAVY, mec='white', mew=1.0, zorder=3)
            if hi > lo: ax.plot(x, hi, 'o', ms=5, mfc='white', mec=NAVY, mew=1.3, zorder=3)
            pc = {0: None, 1: a['confirm_S'], 2: a['confirm_C']}[lo]; pr = {3: None, 2: a['rule_out_O'], 1: a['rule_out_C'], 0: a['rule_out_S']}[hi]
            if pc is not None: ax.text(x + 0.12, lo, fmt(pc), ha='left', va='center', fontsize=6.6, color=NAVY)
            if pr is not None:
                ax.plot(x, hi + 0.5, marker='x', ms=4, mew=1.2, color=ORANGE, zorder=3)
                ax.text(x + 0.12, hi + 0.5, fmt(pr), ha='left', va='center', fontsize=6.6, color=ORANGE)
        ax.set_xticks(range(len(rows)), [lab(d, q) for q in rows], fontsize=7.5); ax.set_xlim(-0.5, len(rows) - 0.2); ax.set_ylim(-0.4, 3.4)
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK, length=0)
        ax.set_title(f"{d['name']}, k = {k}" + ('' if d[f'k{k}']['gap_t'] > 3 else '  (not separated)'), fontsize=8.5, color=INK, loc='left')
        if row == 1: ax.set_xlabel(xl[d['name']], color=INK)
axes[0, 0].set_yticks(range(4), CLS); axes[1, 0].set_yticks(range(4), CLS)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_ladder.pdf'), bbox_inches='tight')
