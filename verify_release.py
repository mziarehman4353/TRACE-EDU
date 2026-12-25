# Verify release SHA-256 and aggregate evidence invariants; no private data required.
from pathlib import Path
import hashlib,csv,json
r=Path(__file__).resolve().parent
entries=[]
for line in (r/'SHA256SUMS.txt').read_text().splitlines():
 h,n=line.split('  ',1); p=r/n
 assert p.is_file(),n
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h,n
 entries.append(n)
actual={p.relative_to(r).as_posix() for p in r.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
assert set(entries)==actual and len(entries)==len(actual)
def rows(n):
 with (r/n).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
t=rows('tables/TABLE_INDEX.csv')
assert len(t)==47 and len({x['table'] for x in t})==47
for v in t: assert len(rows(v['path']))>0,v['table']
assert len(rows('evidence/phase_I/metrics_per_split.csv'))==43
assert len(rows('evidence/phase_III/metrics_per_fold.csv'))==135
assert len(rows('evidence/phase_IV/metrics.csv'))==112
assert len(rows('evidence/phase_IV/condition_registry.csv'))==112
assert all(x['status']=='COMPLETE' for x in rows('evidence/phase_IV/condition_registry.csv'))
c=rows('evidence/phase_IV/primary_confirmatory_contrasts.csv')
assert len(c)==15 and sum(x['ap_superiority'].lower() in ('true','1') for x in c)==10
a=json.loads((r/'evidence/phase_V/independent_audit.json').read_text())
assert sum(a[x]['conditions'] for x in ('phase1','phase3','phase4'))==290
assert sum(a[x]['prediction_events'] for x in ('phase1','phase3','phase4'))==1361844
assert sum(a[x]['metric_values'] for x in ('phase1','phase3','phase4'))==5037
for fmt in ('pdf','svg','png'): assert len(list((r/'figures'/'Main').glob('*.'+fmt)))==7 and len(list((r/'figures'/'Supplementary').glob('*.'+fmt)))==5
for p in r.rglob('*.ipynb'):
 n=json.loads(p.read_text())
 assert all(not x.get('outputs') and x.get('execution_count') is None for x in n['cells'] if x['cell_type']=='code')
print(f'PASS: {len(entries)} file hashes, 47 table-ready exports, 12 figures in three formats, 290 metric conditions and 10/15 primary AP gates.')
