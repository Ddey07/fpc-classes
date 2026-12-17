"""fig_motivation.py -- Figure 1: the readings of the leading components (NHANES) and the same shapes from an
Ornstein-Uhlenbeck covariance. Run from figures_tables/ after analysis/data_analysis.py. Writes ../output/figures/fig_motivation.pdf"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_figs import OI, OUT, panel, D

def zeros(x, y):
    k = np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
    return x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k])

def main():
    nh = D['NHANES']; t = np.array(nh['grid']); V = np.array(nh['eigvec']).T; p1, p2 = V[:, 0].copy(), V[:, 1].copy()
    if p1.sum() < 0: p1 = -p1
    if p2[0] > 0: p2 = -p2
    u = p2 / p1; i0 = np.where(np.diff(u) < 0)[0][0]
    c_in = 0.5 * (0.5 * (u[i0] + u[i0 + 1]) + u[i0 + 1]); c_out = float(np.interp(16.0, t, u))
    # Ornstein-Uhlenbeck covariance on the same grid, length scale 3 hours
    K = np.exp(-np.abs(t[:, None] - t[None, :]) / 3.0); lam, W = np.linalg.eigh(K); W = W[:, ::-1]
    o1, o2 = W[:, 0], W[:, 1]
    if o1.sum() < 0: o1 = -o1
    if o2[0] > 0: o2 = -o2
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.45))
    for ax, (q1, q2), lab in ((a, (p1, p2), 'A'), (c, (o1, o2), 'C')):
        ax.plot(t, q1, color=OI['black'], label='First component'); ax.plot(t, q2, color=OI['purple'], ls='-.', label='Second component')
        ax.axhline(0, color=OI['grey'], lw=.6); ax.set_xlabel('Time of day (hours)'); ax.set_ylabel('Eigenvector entry'); panel(ax, lab)
        ax.set_xticks([8, 12, 16, 20]); ax.set_ylim(-0.33, 0.38)
    a.legend(loc='lower right', fontsize=7, handlelength=2.2)
    tf = np.linspace(9.5, 17.0, 3000); uf = np.interp(tf, t, u); p1f = np.interp(tf, t, p1); out = {}
    b.axvspan(t[i0] - 0.25, t[i0 + 2] + 0.25, color='#E6E6E6', lw=0)
    for lev, col, ls, mk, lab in ((c_out, OI['blue'], '-', 'o', 'Curve A'), (c_in, OI['orange'], '--', 's', 'Curve B')):
        y = p1f * (uf - lev); y = y / np.abs(y).max(); b.plot(tf, y, color=col, ls=ls, label=lab); z = zeros(tf, y); out[lab] = z
        b.plot(z, np.zeros(len(z)), mk, mfc=col, mec='white', ms=3.6, mew=0.5, zorder=3)
    b.axhline(0, color=OI['grey'], lw=.6); b.set_xlabel('Time of day (hours)'); b.set_ylabel('Difference from mean (scaled)')
    b.set_xlim(9.5, 17); b.set_xticks([10, 12, 14, 16]); b.set_ylim(-1.05, 1.25); b.legend(loc='upper left', fontsize=7, handlelength=2.2); panel(b, 'B')
    fig.tight_layout(w_pad=0.9); fig.savefig(f'{OUT}/fig_motivation.pdf', bbox_inches='tight'); plt.close(fig)
    print('crossings', {k: np.round(v, 2).tolist() for k, v in out.items()}, 'OU PC1 min', round(float(o1.min()), 3), 'OU PC2 zero', np.round(zeros(t, o2), 2), 'NHANES PC2 zero', np.round(zeros(t, p2), 2))

if __name__ == '__main__':
    main()
