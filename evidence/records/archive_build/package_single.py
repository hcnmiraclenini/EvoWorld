from pathlib import Path
import zipfile,io,hashlib,csv
dst='single-download.zip'
base='evidence/records/'
with zipfile.ZipFile(dst,'x',compression=zipfile.ZIP_DEFLATED) as zip:
    for folder,arm,stage in [('single','single_withoutTrust_noNear+rank16+two+noLimit','finalists')]:
        if folder!='mae':
            buf=io.BytesIO()
            root=Path(folder)/'pruned'
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as out:
                for p in sorted(root.rglob('*')):
                    name=p.relative_to(root)
                    if p.is_file() and name.parts[0] in ('evoworld_lean','tests','requirements.txt','configuration.json','weights.sha') and '__pycache__' not in str(name):
                        out.write(p,name)
            zip.writestr(base+folder+'.zip',buf.getvalue())
            zip.write(next((Path(folder)/'tables').glob('*.csv')),base+folder+'_live.csv')
        for what in ['lengths','tasks']:
            src=Path('../EvoWorld-Prune-v2/tables')/(stage+'_'+what+'.csv')
            rows=[r for r in csv.DictReader(src.open()) if r['arm']==arm]
            assert len(rows)==(9 if what=='tasks' else 30)
            st=io.StringIO()
            wr=csv.DictWriter(st,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
            zip.writestr(base+folder+'_'+what+'.csv',st.getvalue())
    zip.write('logs/single',base+'single_recovery.log')
    for s in ['single.py','package_single.py']:zip.write(s,base+'archive_build/'+s)
print(hashlib.sha256(Path(dst).read_bytes()).hexdigest())
