from long import *
# Channel-specific direct predictor over multiple time scales. No evaluation targets.
def patches(x,i,d):
 w=7*d
 center=windows(x,i, w).mean(1,keepdims=True)
 scale=np.sqrt(windows(x,i,w).var(1,keepdims=True)+.04)
 def pool(k,width):
    a=windows(x,i,k*width).reshape(len(i),k,width).mean(-1)
    return ((a-center)/scale).clip(-4,4)
 f=np.concatenate((pool(24,1),pool(24,4),pool(48,12),pool(28,d),pool(28,max(1,w//28))),1)
 return f,center,scale
def personal_bank(y,a,d,H):
 year=annual(y[:a],a,d,H)
 x=y[:a]-year[:a]
 i=np.arange(max(28*d,576),a-H+1,max(1,a//2600))
 f,m,s=patches(x,i,d)
 y=((windows(x,i+H,H)-m)/s).clip(-5,5)
 g=f.T@f
 B=np.linalg.solve(g+np.eye(len(g))*len(i)*.23,f.T@y)
 return B.astype('f')
def bank(y,t,d,a,hs,G,C,K):
 H=hs[-1][-1]
 R,P=predict(y,t,d,a,hs,G,C)
 yr=annual(y,a,d,H)
 u=y-yr[:len(y)]
 f,m,s=patches(u,t,d)
 Kout=m+s*(f@K)+yr[t[:,None]+np.arange(H)]
 return R,P,Kout
def calibration(n):
 st=time.time();info=spec[n]
 a=info['end_train'];b=info['end_val'];hs=spans(n);d=day[n];H=hs[-1][-1]
 x=series(n,b)
 f=np.load(D/'stats'/f'{n}.fit.npz')
 assert f['train_sha']==hashlib.sha256(x[:,:a].tobytes()).hexdigest()
 G=f['shared'];C=f['personal']
 iv,q=valdata(n)
 # Validation anchor = A plus 60% of the M correction. No test input.
 assert q.shape==(len(x),len(iv),H)
 vals=[];per=[]
 for c,y in enumerate(x):
    k=personal_bank(y[:a],a,d,H)
    per.append(k)
    aux=bank(y,iv,d,a,hs,G,C[c],k)
    rec=[]
    for l,h in hs:
        keep=iv+h<=b
        t=iv[keep]
        assert len(t)>0 and t.min()>=a and t.max()+h<=b
        base=q[c,keep,l:h]
        truth=windows(y,t+h,h-l)
        vec=[u[keep,l:h]-base for u in aux]+[truth-base]
        mom=[]
        for block in parts(np.stack(vec)):
            z=block.reshape(4,-1).astype('d')
            scale=np.sqrt(np.mean(z[-1]**2)+1e-6)
            w=.55+.45*scale/(np.abs(z[-1])+.45*scale)
            mom.append((z*w)@z.T/len(w))
        rec.append(mom)
    vals.append(rec)
 with open(D/'stats'/f'{n}.cal.npz','xb') as f:
    np.savez(f,moments=vals,K=per,origins=iv)
 print(n,len(iv),time.time()-st,flush=True)
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(5) as pool:pool.map(calibration,sys.argv[1:] or list(spec))
