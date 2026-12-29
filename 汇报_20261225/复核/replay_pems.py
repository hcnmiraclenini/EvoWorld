"""Re-score existing ConDyGNet checkpoints on EvoWorld's train-scaled, stride-one test windows.
Run with Python 3.11, PyTorch >=2.6, NumPy, pandas and scikit-learn. Does not train or select weights.
"""
import argparse, sys, re, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def scores(model, x, positions, batch, scaler=None):
    out=[]
    with torch.inference_mode():
        for k in range(0,len(positions),batch):
            t=positions[k:k+batch]
            seq=torch.from_numpy(np.ascontiguousarray(x[t[:,None]+np.arange(-96,0)]))
            y=model(seq,is_training=False)[0].cpu().numpy()
            truth=x[t[:,None]+np.arange(48)]
            if scaler is not None:
                y=scaler.inverse_transform(y.reshape(-1,y.shape[-1])).reshape(y.shape)
                truth=scaler.inverse_transform(truth.reshape(-1,y.shape[-1])).reshape(y.shape)
            diff=y.astype('float64')-truth
            out.append(np.column_stack([(diff*diff).mean((1,2)),np.abs(diff).mean((1,2))]))
            if k%(batch*125)==0: print(f'{k+len(t)}/{len(positions)}',time.strftime('%H:%M:%S'),flush=True)
    return np.concatenate(out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,help='时序系统调研 根目录')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--task',choices=['PEMS03','PEMS08','both'],default='both')
    ap.add_argument('--local-layout',action='store_true')
    args=ap.parse_args()
    assert args.root is not None
    if args.local_layout:
        p=args.root/'p'; e=args.root/'e'; raw=args.root/'formal'
    else:
        p=args.root/'ConDyGNet_PEMS_adapt_20261225'
        e=args.root/'EvoWorld-20261224'
        raw=args.root/'历史/公开世界模型/FOSA-World/SpectralFlow_20261214/formal/data'
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(p.resolve()))
    from models.ConDyGNet import Model
    torch.manual_seed(2021)
    torch.set_num_threads(args.threads)
    spec=json.loads((e/'evoworld_lean/datasets.json').read_text())
    for name in (['PEMS03','PEMS08'] if args.task=='both' else [args.task]):
        cfg=spec[name]; end=cfg['end_val']; first=cfg['first']; c=cfg['columns']
        a=np.load(raw/(name+'.npz'))['x']
        assert hashlib.sha256(a.tobytes()).hexdigest()==cfg['scaled_sha256']
        assert a.shape==(cfg['end_test'],c) and first==end+96
        ep=p/'dataset'/name/(name+'.npz')
        x=np.load(ep)['data'][:,:,0]
        assert np.isfinite(a).all() and np.isfinite(x).all()
        delta=float(np.abs(x-a).max())
        assert delta < .001
        ck,=p.glob(f'checkpoints_pems_full10*/*{name}*/checkpoint.pth')
        model=Model(SimpleNamespace(seq_len=96,pred_len=48,c_out=c,enc_in=c,d_model=256,d_ff=1024,patch_len=48,R=16,n_heads=4,dropout=.3,e_layers=2,root_path=str(ep.parent),data_path=ep.name,data=name,top_k=.3,mp_layers=2,mp_beta=.2,pos=True))
        model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
        model.eval()
        positions=np.arange(first,len(a)-48+1)
        n=len(positions)//12
        lean=np.load(e/'evidence/origins'/(name+'.npz'))['48_Lean'][:,:2]
        assert len(lean)==len(positions)
        # Reproduce the historical evaluation separately for a sanity check.
        log=p/('test_PEMS03.log' if name=='PEMS03' else 'test_PEMS08_gpu0.log')
        original=np.array(re.findall(r'mse:([.0-9]+), mae:([.0-9]+)',log.read_text())[-1],dtype=float)
        scaler=StandardScaler().fit(x[end:])
        hist=scores(model,scaler.transform(x[end:]),positions[:12*n:12]-end,args.batch,scaler)
        print(name,'archived',original,'CPU check',hist.mean(0),'delta',delta,flush=True)
        np.testing.assert_allclose(original,hist.mean(0),rtol=0,atol=.00001)
        # Use the already train-scaled observations with no test fit.
        new=scores(model,a,positions,args.batch)
        assert new.shape==lean.shape and np.isfinite(new).all()
        df=pd.DataFrame({'origin':positions,'Lean_MSE':lean[:,0],'Lean_MAE':lean[:,1],'ConDyGNet_MSE':new[:,0],'ConDyGNet_MAE':new[:,1]})
        df.to_csv(args.out/(name+'_origins.csv'),index=False)
        obj=dict(dataset=name,torch=str(torch.__version__),batch=args.batch,device='cpu',ckpt=ck.parent.name,ckpt_sha256=digest(ck),model_sha256=digest(p/'models/ConDyGNet.py'),test_log_sha256=digest(log),scaled_sha256=cfg['scaled_sha256'],adapt_vs_formal_maxdiff=delta,first=first,last=int(positions[-1]),count=len(positions),old_count=n,archived=original.tolist(),historical_cpu=hist.mean(0).tolist(),Lean_stride12=lean[:12*n:12].mean(0).tolist(),Lean=lean.mean(0).tolist(),ConDyGNet=new.mean(0).tolist())
        print(obj,flush=True)
        (args.out/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
    main()
