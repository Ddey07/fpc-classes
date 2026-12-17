"""paper_figs.py -- figures of the paper and supplement (vector PDF, Latin Modern, Okabe-Ito colours).

  fig_venn         Figure 2            nested classes (schematic)
  fig_cheb_power   Figure 3            power of the Chebyshev confirmation against the spacing (study 3)
  fig_classes      Supp. Figure S1     readings of the components in NHANES and the Bundesbank yields (data)
  fig_hierarchy    Supp. Figure S2     the testing procedure (schematic)
  fig_osc_power    Supp. Figures S3-S4 power of the oscillation rule-out test (study 1)
  fig_osc          Supp. Figure S5     oscillation rule-out test, level and full versus dyadic set (study 1)
  fig_data         Supp. Figure S6     Chebyshev profile t_min against the spacing (data)
Run from figures_tables/ after analysis/data_analysis.py.  Writes ../output/figures/*.pdf"""
import json, os, csv, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
for f in sum((glob.glob(os.path.join(d, 'lmroman10-*.otf')) for d in ('/usr/share/texmf/fonts/opentype/public/lm', '/usr/share/texlive/texmf-dist/fonts/opentype/public/lm',
              '/usr/local/texlive/*/texmf-dist/fonts/opentype/public/lm', '/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm')), []):
    fm.fontManager.addfont(f)                                                    # Latin Modern if a TeX installation provides it
plt.rcParams.update({'font.family': ['Latin Modern Roman', 'DejaVu Serif'], 'font.size': 9, 'mathtext.fontset': 'cm', 'axes.titlesize': 9,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.4, 'pdf.fonttype': 3})
OI = dict(blue='#0072B2', orange='#E69F00', green='#009E73', purple='#CC79A7', sky='#56B4E9', red='#D55E00', black='#000000', grey='#7F7F7F')
OUT = os.path.join(HERE, '..', 'output', 'figures'); os.makedirs(OUT, exist_ok=True)
SUM = os.path.join(HERE, '..', 'simulations', 'summaries')
ALIAS = {'Glucose': 'CGM', 'Federal Reserve': 'Fed'}
try:
    D = {ALIAS.get(d['name'], d['name']): d for d in json.load(open(os.path.join(HERE, '..', 'output', 'data_results.json')))}
except FileNotFoundError:
    D = {}                                                                        # the data figures need analysis/data_analysis.py first

def panel(ax, s): ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')

def hhmm(x, _=None):
    h = int(np.floor(x)); m = int(round((x - h) * 60)); return f'{h}:{m:02d}'

# ---------------------------------------------------------------- Figure 1: what the classes license (NHANES k = 2, Bundesbank k = 3)
def fig_classes():
    """Proposition 1 in two data sets, in three steps per row: the components, the ratio condition, and the crossings of
    curves built from the components. Top: NHANES, two components. Bottom: Bundesbank, three components."""
    def zeros(x, y):
        k = np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
        return x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k])
    nh = D['NHANES']; t = np.array(nh['grid']); V = np.array(nh['eigvec']).T
    p1, p2 = V[:, 0], V[:, 1]
    if p2[0] > 0: p2 = -p2
    u = p2 / p1; i0 = np.where(np.diff(u) < 0)[0][0]
    c_in = 0.5 * (0.5 * (u[i0] + u[i0 + 1]) + u[i0 + 1])            # value inside the dip: three crossings
    c_out = float(np.interp(16.0, t, u))                              # value where u is monotone: one crossing
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6)); (a, b, c), (d, e, f) = axs
    a.plot(t, p1, color=OI['black'], label='PC1'); a.plot(t, p2, color=OI['purple'], ls='-.', label='PC2'); a.axhline(0, color=OI['grey'], lw=.6)
    a.set_xlabel('Time of day (hours)'); a.set_ylabel('Eigenvector entry'); a.legend(loc='lower right'); panel(a, 'A')
    for ax in (b, c): ax.axvspan(t[i0] - 0.25, t[i0 + 2] + 0.25, color='#E6E6E6', lw=0)
    b.plot(t, u, color=OI['black'], marker='o', ms=2.2, lw=1)
    for lev, col, mk in ((c_out, OI['blue'], 'o'), (c_in, OI['orange'], 's')):
        z = zeros(t, u - lev); b.plot(z, np.full(len(z), lev), mk, mfc=col, mec='white', ms=5, zorder=3)
    b.set_xlabel('Time of day (hours)'); b.set_ylabel('Ratio PC2 / PC1'); panel(b, 'B')
    tf = np.linspace(9, 17, 1500); uf = np.interp(tf, t, u); p1f = np.interp(tf, t, p1); out = {}
    for lev, col, ls, mk, lab in ((c_out, OI['blue'], '-', 'o', 'One crossing'), (c_in, OI['orange'], '--', 's', 'Three crossings')):
        y = p1f * (uf - lev); y = y / np.abs(y).max(); c.plot(tf, y, color=col, ls=ls, label=lab); z = zeros(tf, y); out[lab] = z
        c.plot(z, np.zeros(len(z)), mk, mfc=col, mec='white', ms=5, zorder=3)
    c.axhline(0, color=OI['grey'], lw=.6); c.set_xlim(9, 17); c.set_ylim(-1.05, 1.6)
    c.set_xlabel('Time of day (hours)'); c.set_ylabel('Difference from mean (scaled)'); c.legend(loc='upper left'); panel(c, 'C')
    bb = D['Bundesbank']; W = np.array(bb['eigvec']).T; q1, q2, q3 = W[:, 0], W[:, 1], W[:, 2]
    if q2[0] > 0: q2 = -q2
    if q3[0] < 0: q3 = -q3
    uu, ww = q2 / q1, q3 / q1; mat = np.arange(1, 11)
    for q, col, ls, lab in ((q1, OI['black'], '-', 'PC1'), (q2, OI['purple'], '-.', 'PC2'), (q3, OI['green'], ':', 'PC3')): d.plot(mat, q, color=col, ls=ls, label=lab)
    d.axhline(0, color=OI['grey'], lw=.6); d.set_xlabel('Maturity (years)'); d.set_ylabel('Eigenvector entry')
    d.legend(loc='upper right', ncol=3, columnspacing=0.8, handlelength=1.8, borderaxespad=0.1); d.set_ylim(-0.68, 0.98); d.set_xticks([2, 4, 6, 8, 10]); panel(d, 'D')
    sl, ic = np.polyfit([uu[1], uu[7]], [ww[1], ww[7]], 1); ic += 0.05 * (ww.max() - ww.min())
    e.plot(uu, ww, color=OI['black'], marker='o', ms=2.2, lw=1)
    for j_, off in ((0, (5, 0)), (4, (5, -10)), (9, (-14, 5))): e.annotate(f'{j_ + 1} y', (uu[j_], ww[j_]), textcoords='offset points', xytext=off, fontsize=7.5)
    xs = np.linspace(uu.min(), uu.max(), 10); e.plot(xs, sl * xs + ic, color=OI['red'], ls='--', lw=1)
    fz = ww - (sl * uu + ic); zc = zeros(uu, fz); e.plot(zc, sl * zc + ic, 'D', mfc=OI['red'], mec='white', ms=4.5, zorder=3)
    e.set_xlabel('Ratio PC2 / PC1'); e.set_ylabel('Ratio PC3 / PC1'); panel(e, 'E')
    mf = np.linspace(1, 10, 500); fv = np.interp(mf, mat, q1 * fz); fv = fv / np.abs(fv).max()
    f.plot(mf, fv, color=OI['red'], ls='--'); zm = zeros(mf, fv); f.plot(zm, np.zeros(len(zm)), 'D', mfc=OI['red'], mec='white', ms=4.5, zorder=3)
    f.axhline(0, color=OI['grey'], lw=.6); f.set_xticks([2, 4, 6, 8, 10]); f.set_xlabel('Maturity (years)'); f.set_ylabel('Difference from mean (scaled)'); panel(f, 'F')
    fig.tight_layout(h_pad=1.2, w_pad=0.8); fig.savefig(f'{OUT}/fig_classes.pdf', bbox_inches='tight'); plt.close(fig)
    print('Fig2: dip', hhmm(t[i0]), '-', hhmm(t[i0 + 2]), '| crossings', {k: [hhmm(x) for x in v] for k, v in out.items()}, '| Bundesbank crossings at maturities', np.round(zm, 2))

# ---------------------------------------------------------------- levels, tests, and interpretations
def fig_hierarchy():
    from matplotlib.patches import FancyBboxPatch
    rows = [('Separation of the\nleading eigenvalues', '#F2F2F2', 'black', 'Eigengap statistic $t_{\\mathrm{gap}}$\n(condition for every eigenvector test)',
             'Components identified;\notherwise no verdict'),
            ('Sign-change class $\\mathcal{S}_k$', '#D6E6F5', 'black', 'Test 1: confirmation (simultaneous band)\nTest 2: rule-out (simultaneous band)',
             'Single components: $\\phi_1$ one-signed,\n$\\phi_j$ with $j-1$ sign changes'),
            ('Chebyshev class $\\mathcal{C}_k(g)$\nat lag $g$', '#93BEE3', 'black', 'Test 3: confirmation (intersection-union)\nTest 4: rule-out (moment inequalities)\non nested lags $g$',
             'Mixtures of $r\\leq k$ components:\nat most $r-1$ crossings of the mean\non every subgrid of lag $g$'),
            ('Oscillatory class $\\mathcal{O}_k$', '#3E7FBF', 'white', 'Test 5: rule-out (signed canonical\ncorrelations); confirmation not\npossible (Theorem 1)',
             'Shapes implied by the sign\nstructure of the dependence,\nat every lag')]
    H, gap = 1.1, 0.34; xs = [(0.0, 3.0), (3.35, 4.0), (7.7, 3.95)]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for j, hd in enumerate(('Level', 'Proposed tests', 'Interpretation supported')):
        ax.text(xs[j][0] + xs[j][1] / 2, 5.95, hd, ha='center', va='center', fontsize=9, fontweight='bold')
    for i, (cl, fc, tc, te, it) in enumerate(rows):
        y = 5.62 - (i + 1) * H - i * gap
        for j, (txt, fcol, col) in enumerate(((cl, fc, tc), (te, '#FAFAFA', 'black'), (it, '#F4F8FC', 'black'))):
            x0, w = xs[j]
            ax.add_patch(FancyBboxPatch((x0, y), w, H, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fcol, ec='#7F7F7F' if j else '#2B2B2B', lw=.7))
            ax.text(x0 + w / 2, y + H / 2, txt, ha='center', va='center', fontsize=7.2 if j else 8, color=col, linespacing=1.2)
        for j in (0, 1):
            ax.annotate('', xy=(xs[j + 1][0] - 0.03, y + H / 2), xytext=(xs[j][0] + xs[j][1] + 0.03, y + H / 2), arrowprops=dict(arrowstyle='->', color='#7F7F7F', lw=.8))
        if i < 3:
            ax.annotate('', xy=(xs[0][0] + 1.5, y - gap + 0.02), xytext=(xs[0][0] + 1.5, y - 0.02), arrowprops=dict(arrowstyle='->', color='black', lw=.9))
            ax.text(1.62, y - gap / 2, ('then', 'subclass at $g = 1$', 'subclass for every $g$')[i], fontsize=7, va='center')
    ax.set_xlim(-0.05, 11.7); ax.set_ylim(-0.05, 6.2); ax.axis('off')
    fig.savefig(f'{OUT}/fig_hierarchy.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: Chebyshev confirmation power against spacing
def fig_cheb_power():
    sc = json.load(open(os.path.join(SUM, 'study3', 'spacing_curve.json')))
    des = [('tilt', 'Level + tilt', OI['black'], '-'), ('greens', "Green's matrix", OI['green'], '--'), ('ou', 'OU', OI['blue'], '-'),
           ('matern32', 'Matérn 3/2', OI['orange'], '-.'), ('se', 'Squared exp.', OI['purple'], ':'), ('mcos0.2', 'Matérn + cosine', OI['red'], (0, (5, 1, 1, 1, 1, 1)))]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey=True)
    for i, k in enumerate((2, 3)):
        for j, (col, N) in enumerate(((2, 1000), (3, 3000))):
            ax = axs[i, j]
            for key, lab, c, ls in des:
                rows = sc.get(f'{key}_k{k}');
                if not rows: continue
                r = np.array(rows, float); ax.plot(r[:, 0] * 24 / 47, r[:, col], color=c, ls=ls, label=lab)
            ax.axhline(0.8, color=OI['grey'], lw=.6, ls=':'); ax.axhline(0.05, color=OI['grey'], lw=.6)
            ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, 24); ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
            if i == 1: ax.set_xlabel('Spacing between window points (hours)')
            if j == 0: ax.set_ylabel(f'Power, $k = {k}$')
            if i == 0: ax.set_title(f'$N = {N}$', fontsize=9)
            panel(ax, 'ABCD'[2 * i + j])
    h, l = axs[0, 0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=7.5, handlelength=2.6)
    fig.savefig(f'{OUT}/fig_cheb_power.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: oscillation rule-out, level and full versus dyadic set
def fig_osc():
    r = list(csv.DictReader(open(os.path.join(SUM, 'study1', 'summary.csv'))))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a, b = axs
    names = [('O2_full', 'O2_dyadic', 'O2_either', 'null_O2_full', 2), ('O3_full', 'O3_dyadic', 'O3_either', 'null_O3_full', 3)]
    rng = np.random.default_rng(0); xt = []
    for g, (f, dy, ei, nl, k) in enumerate(names):
        for h, (key, lab, c, m) in enumerate(((f, 'Full', OI['blue'], 'o'), (dy, 'Dyadic', OI['orange'], 's'), (ei, 'Either', OI['green'], '^'))):
            v = np.array([float(x[key]) for x in r if x[nl] == '1' and x[key] not in ('', 'None')])
            x0 = 3.6 * g + h; xt.append((x0, f'{lab}\norder {k}'))
            a.scatter(x0 + rng.uniform(-.25, .25, len(v)), v, s=6, color=c, marker=m, alpha=.6, lw=0)
    se = np.sqrt(.05 * .95 / 300)
    a.axhline(0.05, color=OI['grey'], lw=.8); a.axhline(0.05 + 2 * se, color=OI['grey'], lw=.6, ls=':')
    a.set_xticks([x for x, _ in xt]); a.set_xticklabels([l for _, l in xt], fontsize=7); a.set_ylabel('Rejection rate under the null'); panel(a, 'A')
    for k, c, m in ((2, OI['black'], 'o'), (3, OI['purple'], 's')):
        v = [(float(x[f'O{k}_full']), float(x[f'O{k}_dyadic']), float(x[f'O{k}_either'])) for x in r
             if x[f'null_O{k}_full'] == '0' and x[f'O{k}_full'] not in ('', 'None') and x[f'O{k}_dyadic'] not in ('', 'None')]
        v = np.array(v); b.scatter(v[:, 0], v[:, 1], s=9, color=c, marker=m, alpha=.7, lw=0, label=f'Order {k}')
    b.plot([0, 1], [0, 1], color=OI['grey'], lw=.6); b.set_xlabel('Power, full constraint set'); b.set_ylabel('Power, dyadic subset'); b.legend(loc='lower left', bbox_to_anchor=(0.18, 1.0), ncol=2, borderaxespad=0.2); panel(b, 'B')
    b.set_xlim(-.02, 1.02); b.set_ylim(-.02, 1.02); b.set_aspect('equal')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_osc.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Figure 4: data, Chebyshev resolution profile
def fig_data():
    cols = [('NHANES', 'Spacing (hours)', lambda q, d: q['lag'] * 0.5, [0.5, 1, 2, 4, 8], ['0.5', '1', '2', '4', '8']),
            ('CGM', 'Spacing (hours)', lambda q, d: q['lag'] * 0.5, [0.5, 1, 2, 4, 8, 16], ['0.5', '1', '2', '4', '8', '16']),
            ('Bundesbank', 'Spacing (years)', lambda q, d: q['lag'] * 1.0, [1, 2, 4, 8], ['1', '2', '4', '8']),
            ('Fed', 'Spacing (maturity steps)', lambda q, d: q['lag'], [1, 2, 4], ['1', '2', '4'])]
    title = {'NHANES': 'NHANES', 'CGM': 'Glucose', 'Bundesbank': 'Bundesbank', 'Fed': 'Federal Reserve'}
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.2), sharey='row')
    for j, (nm, xl, fx, tk, tl) in enumerate(cols):
        d = D[nm]
        for i, k in enumerate((2, 3)):
            ax = axs[i, j]; prof = d[f'k{k}']['rows']; x = [fx(q, d) for q in prof]; y = [q['t_min'] for q in prof]
            ax.plot(x, y, color=OI['blue'] if k == 2 else OI['orange'], marker='o' if k == 2 else 's', ls='-' if k == 2 else '--', ms=4)
            ax.axhline(1.645, color=OI['grey'], lw=.8, ls=':'); ax.axhline(0, color=OI['grey'], lw=.6)
            ax.set_xscale('log', base=2); ax.set_xticks(tk); ax.set_xticklabels(tl); ax.minorticks_off()
            ax.set_xlim(tk[0] / 1.4, tk[-1] * 1.4)
            if i == 1: ax.set_xlabel(xl)
            if j == 0: ax.set_ylabel(f'$t_{{\\min}}$, $k = {k}$')
            if i == 0: ax.set_title(title[nm], fontsize=9)
            panel(ax, 'ABCDEFGH'[4 * i + j])
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_data.pdf', bbox_inches='tight'); plt.close(fig)



# ---------------------------------------------------------------- Figure 1 (introduction): nested classes as a Venn diagram
def fig_venn():
    from matplotlib.patches import Ellipse, Rectangle
    fills = {'U': '#F2F2F2', 'S': '#D6E6F5', 'C': '#93BEE3', 'O': '#3E7FBF'}
    ell = {'S': (5.55, 3.0, 8.5, 5.5), 'C': (6.35, 3.0, 6.1, 4.3), 'O': (7.25, 3.0, 3.4, 2.7)}
    def base(ax):
        ax.add_patch(Rectangle((0, 0), 10, 6.6, fc=fills['U'], ec='#7F7F7F', lw=.8))
        for k in ('S', 'C', 'O'):
            x, y, w, h = ell[k]; ax.add_patch(Ellipse((x, y), w, h, fc=fills[k], ec='#2B2B2B', lw=.9))
        ax.set_xlim(-0.05, 10.05); ax.set_ylim(-0.05, 6.65); ax.set_aspect('equal'); ax.axis('off')
        ax.text(0.15, 6.45, 'Positive definite covariances', fontsize=7.5, va='top')
        ax.text(2.3, 4.25, r'$\mathcal{S}_k$', fontsize=10, ha='center', va='center')       # inside S, away from the C boundary
        ax.text(4.35, 4.05, r'$\mathcal{C}_k$', fontsize=10, ha='center', va='center')      # inside C, away from the O boundary
        ax.text(7.25, 3.85, r'$\mathcal{O}_k$', fontsize=10, ha='center', va='center', color='white')
    def boundary(t):
        x, y, w, h = ell['O']; return x + w / 2 * np.cos(t), y + h / 2 * np.sin(t)
    fig = plt.figure(figsize=(7.0, 3.55))
    a = fig.add_axes([0.0, 0.30, 0.485, 0.66]); b = fig.add_axes([0.515, 0.30, 0.485, 0.66])
    base(a)
    pts = [(0.8, 1.05, '1'), (2.3, 3.0, '2'), (2.3, 1.95, '3'), (4.35, 3.05, '4'), (4.35, 2.0, '5'), (7.75, 2.45, '6')]
    for x, y, lab in pts:
        white = lab == '6'
        a.plot(x, y, 'o', ms=3.5, color='white' if white else OI['black'])
        a.text(x + 0.22, y, lab, fontsize=8, va='center', color='white' if white else 'black')
    for t in np.deg2rad([150, 180, 210]):
        x, y = boundary(t); a.plot(x, y, 's', ms=4, color=OI['orange'], mec=OI['black'], mew=.5)
    x, y = boundary(np.deg2rad(180)); a.text(x + 0.28, y, '7', fontsize=8, va='center', color='white')
    panel(a, 'A'); a.texts[-1].set_position((0.0, 1.02))
    base(b)
    for x, y, lab, c in ((1.05, 0.75, 'No shape\ninterpretation', OI['black']), (2.3, 2.75, 'Single\ncomponents', OI['black']),
                         (4.45, 2.75, 'Mixtures of\ncomponents', OI['black']), (7.4, 2.75, 'Shapes implied\nby dependence', 'white')):
        b.text(x, y, lab, fontsize=7.5, ha='center', va='center', color=c)
    panel(b, 'B'); b.texts[-1].set_position((0.0, 1.02))
    key = [('Outside $\\mathcal{S}_k$', '1  Periodic dependence', ''),
           ('In $\\mathcal{S}_k$, not $\\mathcal{C}_k$', '2  Smooth dependence plus a linear trend', '3  Ratio of the first two components with a dip'),
           ('In $\\mathcal{C}_k$, not $\\mathcal{O}_k$', '4  Random level and slope plus local noise', '5  Mixture of two time scales'),
           ('In $\\mathcal{O}_k$', '6  Smooth dependence with long range', '7  Markov processes, on the boundary (squares)')]
    for i, (h, t1, t2) in enumerate(key):
        y = 0.235 - i * 0.058
        fig.text(0.02, y, h, fontsize=7.5, fontweight='bold', va='center'); fig.text(0.2, y, t1, fontsize=7.5, va='center'); fig.text(0.5, y, t2, fontsize=7.5, va='center')
    fig.savefig(f'{OUT}/fig_venn.pdf', bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- oscillation rule-out power, heat maps for orders two and three
def fig_osc_power():
    V1 = list(csv.DictReader(open(os.path.join(SUM, 'study1', 'summary.csv'))))
    reg = [x for x in V1 if x['scheme'] == 'regular' and x['dist'] == 'gauss']
    names = [('se', 'Squared exponential'), ('matern32', "Matérn 3/2"), ('ou', 'OU'), ('greens', "Green's matrix"), ('ar2_0.1', 'AR(2), angle 0.1'),
             ('ou_nug', 'OU plus nugget'), ('mcos0.1', 'Matérn plus cosine, 0.1'), ('mcos0.2', 'Matérn plus cosine, 0.2'), ('oumix', 'OU mixture'),
             ('ar2_0.3', 'AR(2), angle 0.3'), ('tilt', 'Level and tilt'), ('wiggle', 'Level, tilt, and wiggle'), ('cheb_int', 'Designed, interior'),
             ('cheb_flat', 'Designed, flat step'), ('cheb_dip0.5', 'Designed, dip 0.5'), ('cheb_dip2', 'Designed, dip 2'), ('setrend', 'SE plus trend'), ('periodic', 'Periodic')]
    cols = [(12, 100), (12, 300), (12, 1000), (12, 3000), (24, 100), (24, 300), (24, 1000), (24, 3000), (48, 300), (48, 1000), (48, 3000), (96, 1000), (96, 3000)]
    num = lambda v: None if v in ('', 'None') else float(v)
    def cell(d, p, N, k):
        v = [x for x in reg if x['design'] == d and x['p'] == str(p) and x['N'] == str(N)]
        if not v: return None, None
        x = v[0]; key = 'dyadic' if (k == 3 and p == 96) else 'either'
        nul = (x[f'null_O{k}_dyadic'] == '1') if key == 'dyadic' else (x[f'null_O{k}_full'] == '1' and x[f'null_O{k}_dyadic'] == '1')
        return num(x[f'O{k}_{key}']), nul
    from matplotlib.patches import Rectangle
    cmap = plt.get_cmap('Blues')
    heads = {'null': 'Null hypothesis true (oscillatory, or oscillatory off the diagonal): rejection rate, in parentheses',
             'mixed': 'Null hypothesis true on some grids only (grey cells) and false on the others',
             'alt': 'Null hypothesis false (non-oscillatory design): power'}
    for k in (2, 3):
        fig, ax = plt.subplots(figsize=(7.0, 3.95))
        rows = [(d, lab) for d, lab in names if any(cell(d, p, N, k)[0] is not None for p, N in cols)]
        def status(d):
            nl = [cell(d, p, N, k)[1] for p, N in cols if cell(d, p, N, k)[0] is not None]
            return 'null' if all(nl) else ('alt' if not any(nl) else 'mixed')
        items = []
        for grp in ('null', 'mixed', 'alt'):
            g = [(d, lab) for d, lab in rows if status(d) == grp]
            if g: items.append(('hdr', grp)); items += [('row', d, lab) for d, lab in g]
        y, ticks, tlabs = 0.0, [], []
        for it in items:
            if it[0] == 'hdr':
                y += 0.25 if y else 0
                ax.text(0.02, y + 0.42, heads[it[1]], ha='left', va='center', fontsize=7.2, fontstyle='italic', fontweight='bold')
                y += 0.85; continue
            _, d, lab = it
            for j, (p, N) in enumerate(cols):
                v, nul = cell(d, p, N, k)
                if v is None: continue
                if nul:
                    ax.add_patch(Rectangle((j, y), 1, 1, fc='#EDEDED', ec='white', lw=1))
                    ax.text(j + 0.5, y + 0.5, f'({v:.2f})', ha='center', va='center', fontsize=6, color='#6B6B6B')
                else:
                    ax.add_patch(Rectangle((j, y), 1, 1, fc=cmap(0.08 + 0.85 * v), ec='white', lw=1))
                    ax.text(j + 0.5, y + 0.5, f'{v:.2f}', ha='center', va='center', fontsize=6.3, color='white' if v > 0.55 else 'black')
            ticks.append(y + 0.5); tlabs.append(lab); y += 1
        ax.set_xlim(0, len(cols)); ax.set_ylim(y, -1.15)
        ax.set_yticks(ticks); ax.set_yticklabels(tlabs, fontsize=7.5)
        ax.set_xticks(np.arange(len(cols)) + 0.5); ax.set_xticklabels([str(N) for _, N in cols], fontsize=7)
        ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
        start = 0
        for p in (12, 24, 48, 96):
            n = sum(1 for q, _ in cols if q == p)
            ax.text(start + n / 2, -0.55, f'{p} points', ha='center', va='center', fontsize=7.5)
            ax.plot([start + 0.1, start + n - 0.1], [-0.2, -0.2], color='black', lw=0.6)
            start += n
        ax.set_xlabel('Number of curves $N$', fontsize=8)
        fig.tight_layout(); fig.savefig(f'{OUT}/fig_osc_power{"" if k == 2 else "3"}.pdf', bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    fig_venn(); fig_hierarchy(); fig_cheb_power(); fig_osc(); fig_osc_power()
    if D: fig_classes(); fig_data()
    else: print('skipped fig_classes and fig_data: run analysis/data_analysis.py first')
    print('done')
