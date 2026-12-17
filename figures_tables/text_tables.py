"""text_tables.py -- plain-text versions of Table 2 (class reports of the data), Supplementary Table S4 (designs and true
classes on 24 points) and Supplementary Table S10 (rule-out tests with and without the eigengap condition).
Run from figures_tables/ after analysis/data_analysis.py (Table 2 only needs it).  Prints to the screen."""
import os, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); SUM = os.path.join(HERE, '..', 'simulations', 'summaries')
CLS = ['Out', 'S', 'C', 'O']

def table2():
    f = os.path.join(HERE, '..', 'output', 'data_results.json')
    if not os.path.exists(f): print('Table 2: run analysis/data_analysis.py first\n'); return
    print('Table 2. Class reports (interval [lower, upper]; finest lag with lower end C, confirmed from coarse to fine)')
    print(f'{"Data (N, p)":28s} k  t_gap  native   finest Chebyshev lag             oscillatory (theta_min)   p-value')
    for d in json.load(open(f)):
        for k in (2, 3):
            r = d[f'k{k}']; rows = sorted(r['rows'], key=lambda q: -q['lag']); fin = None
            for q in rows:                                         # coarse to fine, stop at the first lag without lower end C
                if q['interval'][0] < 2: break
                fin = q
            nat = next(q for q in r['rows'] if q['lag'] == 1)['interval']
            th = d['O'].get(f'theta{k}', d['O'].get(f'theta{k}_dyadic'))
            pv = lambda x: '< 0.001' if x < 0.001 else f'= {x:.3f}'
            sp = lambda q: f"{q['spacing']:g} {d['unit']}" if q['spacing'] else f"{q['lag']} maturity steps"
            fs = 'none' if fin is None else f"{sp(fin)}, [{CLS[fin['interval'][0]]}, {CLS[fin['interval'][1]]}], p {pv(fin['adj']['confirm_C'])}"
            print(f'{d["name"] + " (" + format(d["N"], ",") + ", " + str(d["p"]) + ")" if k == 2 else "":28s} {k}  {r["gap_t"]:5.1f}  '
                  f'[{CLS[nat[0]]}, {CLS[nat[1]]}]  {fs:38s} {"excluded" if r["p_O"] <= 0.05 else "consistent"} ({th:.2f})   {r["p_O"]:.3f}')
    print()

def table_s4():
    print('Supplementary Table S4. True classes on a regular grid of 24 points (0 outside S, 1 S not C, 2 C not O, 3 O) and theta_min')
    for r in csv.DictReader(open(os.path.join(SUM, 'study1', 'truth_table.csv'))):
        if r['p'] == '24' and r['grid'] == 'regular':
            print(f"  {r['design']:12s} k=2: {r['class_k2']}  k=3: {r['class_k3']}  theta_min {abs(float(r['pop_O2_full'])) if abs(float(r['pop_O2_full'])) < 5e-4 else float(r['pop_O2_full']):.3f}")
    print()

def table_s10():
    a = json.load(open(os.path.join(SUM, 'study2', 'analysis_v2.json')))['rule_out_level']
    print('Supplementary Table S10. Rule-out tests on true nulls in study 2, without and with the eigengap condition t_gap > 3')
    for key, lab in (('C rule-out h1 all', 'Chebyshev, spacing 2.2 h'), ('C rule-out h2 all', 'Chebyshev, spacing 4.4 h'),
                     ('C rule-out h4 all', 'Chebyshev, spacing 8.7 h'), ('S rule-out all', 'Sign-change')):
        v = a[key]; print(f"  {lab:26s} null cells {v['n']:4d}  largest rate {v['max_raw']:.3f} ({v['above_raw']} above)  "
                          f"with condition {v['max_gap']:.3f} ({v['above_gap']} above)")

if __name__ == '__main__':
    table2(); table_s4(); table_s10()
