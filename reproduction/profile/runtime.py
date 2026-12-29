from pathlib import Path
import os,sys
D = Path(__file__).resolve().parent
ROOT = D.parents[1]
def local(path):
    p=Path(path)
    if not p.is_absolute():p=ROOT/p
    if '..' in p.parts or not p.is_relative_to(ROOT) or p.resolve()!=p:
        raise ValueError('Path must be inside the repository without links: '+str(p))
    return p
RUN = local(os.environ.get('PROFILE_RUN',str(D)))
def configure():
    if not RUN.is_dir():raise FileNotFoundError(RUN)
    for name in ('.runtime','work','review','logs','results'):
        local(RUN/name).mkdir(exist_ok=True)
    for name in ('weights','stats','reports','ew_ensemble'):
        if not local(D/name).is_dir():raise FileNotFoundError(name)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
        os.environ[k]='1'
    for k in ('HOME','TMPDIR','CUDA_CACHE_PATH','XDG_CACHE_HOME','TORCH_HOME'):
        os.environ[k]=str(RUN/'.runtime')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['PYTHONNOUSERSITE']='1'
    os.environ['PROFILE_RUN']=str(RUN)
    os.environ.pop('PYTHONPATH',None)
    sys.dont_write_bytecode=True
    # Reject attempts to use a different local project for experiment inputs.
    # The remote user's project area is a sibling of the repository. A shallow
    # or relocated checkout must never turn the filesystem root into a deny-list.
    user_area = next((d for d in ROOT.parents if d.name=='huangchanni' and
                      d.parent.name=='data3' and d.parent.parent == Path('/root')),None)
    if user_area is None:
        os.chdir(D)
        return
    root_anchor=str(user_area)+'/'
    def audit(event,args):
        if event not in ('open','os.listdir','os.scandir') or not args or not isinstance(args[0],(str,bytes)):return
        p=os.path.abspath(os.fsdecode(args[0]))
        if p.startswith(root_anchor) and not p.startswith(str(ROOT)+'/') and p!=str(ROOT):
            raise PermissionError('Outside experiment repository: '+p)
    sys.addaudithook(audit)
    os.chdir(D)
