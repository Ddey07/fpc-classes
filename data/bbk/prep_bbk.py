"""Download Bundesbank monthly Svensson zero yields (1-10 y) and form the Lord-Pelsser panel."""
import numpy as np, re, subprocess, os
here = os.path.dirname(os.path.abspath(__file__))
for m in range(1, 11):
    url = f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/M.I.ZST.ZI.EUR.S1311.B.A604.R{m:02d}XX.R.A.A._Z._Z.A?format=csv"
    subprocess.run(["curl", "-s", "-L", "--max-time", "60", "-o", os.path.join(here, f"m{m:02d}.csv"), url], check=True)
def read(f):
    d = {}
    for line in open(f, encoding='utf-8-sig'):
        mm = re.match(r'^(\d{4}-\d{2});([0-9,.-]+);', line)
        if mm: d[mm.group(1)] = float(mm.group(2).replace(',', '.'))
    return d
S = [read(os.path.join(here, f'm{m:02d}.csv')) for m in range(1, 11)]
dates = sorted(set.intersection(*[set(s) for s in S]))
Y = np.array([[s[d] for s in S] for d in dates])
np.savetxt(os.path.join(here, 'yields_monthly_1to10.csv'), Y, delimiter=','); open(os.path.join(here, 'dates.txt'), 'w').write('\n'.join(dates))
i0, i1 = dates.index('1980-01'), dates.index('2004-06')
np.savetxt(os.path.join(here, 'logret_1980_2004.csv'), np.diff(np.log(Y[i0:i1 + 1]), axis=0), delimiter=',')
np.savetxt(os.path.join(here, 'changes_full.csv'), np.diff(Y, axis=0), delimiter=',')
print('months', len(dates), dates[0], dates[-1])
