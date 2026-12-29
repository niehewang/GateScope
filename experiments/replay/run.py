from pathlib import Path
import hashlib
from replay import evaluate
def main(outdir):
 home=Path(__file__).parent
 source=home.parent/'main'/'out'
 rows=(home/'manifest.csv').read_text().splitlines()
 assert len(rows)==34
 for line in rows:
  name,h=line.split(',')
  assert hashlib.sha256((source/name).read_bytes()).hexdigest()==h
 evaluate(source,outdir)
