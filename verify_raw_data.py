# Verify exact seven-table OULAD provenance without reading student records into memory.
import csv, hashlib, sys, zipfile
from pathlib import Path
from contextlib import nullcontext
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'evidence/phase_IV/raw_source_manifest.csv').open()))
src=Path(sys.argv[1]); assert src.exists(), src
def digest(f):
 h=hashlib.sha256(); n=0
 for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk); n+=len(chunk)
 return n,h.hexdigest()
with (zipfile.ZipFile(src) if src.is_file() else nullcontext(None)) as z:
 for row in rows:
  name=row['table']+'.csv'
  if z:
   matches=[p for p in z.namelist() if Path(p).name==name]
   assert len(matches)==1, (name,matches)
   f=z.open(matches[0])
  else:
   matches=list(src.rglob(name))
   assert len(matches)==1,(name,matches)
   f=matches[0].open('rb')
  with f: n,h=digest(f)
  assert n==int(row['bytes']) and h==row['sha256'], (name,n,h)
  print('PASS',name,n,h)
print('PASS: all seven table fingerprints match. ZIP container identity is recorded separately.')
