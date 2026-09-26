"""Verify completed trainable-backbone artifacts."""
import json
import pandas as pd
from .common import ROOT, write_json

def main():
    base=ROOT/'results/scratch'; checks={}
    for condition in ['balanced','lowshot42','longtail50']:
        runs=pd.read_csv(base/condition/'training_runs.csv'); tests=pd.read_csv(base/condition/'test_by_seed.csv')
        if len(runs)!=9 or len(tests)!=9: raise AssertionError(f'{condition}: expected 9 runs and 9 tests')
        if set(runs.status)!={'complete'}: raise AssertionError(f'{condition}: failed run')
        if tests.duplicated(['geometry','seed']).any(): raise AssertionError(f'{condition}: duplicate test')
        checks[condition]={'training_runs':9,'test_evaluations':9,'failures':0}
    pdfs=sorted((ROOT/'figures/scratch').glob('*.pdf'))
    if len(pdfs)!=2 or any(p.read_bytes()[:4]!=b'%PDF' for p in pdfs): raise AssertionError('invalid scratch PDFs')
    taxonomy=json.loads((ROOT/'configs/nwpu_taxonomy.json').read_text())
    if taxonomy.get('human_verified'): raise AssertionError('taxonomy unexpectedly verified')
    result={'status':'verified','training_runs':27,'test_evaluations':27,'failures':0,'taxonomy_human_verified':False,'conditions':checks,'pdfs':[p.name for p in pdfs]}
    write_json(base/'verification.json',result); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
