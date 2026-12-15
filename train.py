"""Sequence classification with full backpropagation through eight steps."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,log_loss
import json,time

X,y=load_digits(return_X_y=True)
X=X.reshape(-1,8,8)/16
dev,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
train,val=train_test_split(dev,test_size=.2,stratify=y[dev],random_state=42)
H=32
def sigmoid(x):
    return 1/(1+np.exp(-x))

def run(params,x,target=None):
    W,b,V,a=params
    lstm=len(b)>H
    h=c=np.zeros((len(x),H))
    cache=[]
    for row in x.transpose(1,0,2):
        z=np.column_stack((row,h))
        u=z@W+b
        if lstm:
            i,f,o,g=np.split(u,4,axis=1)
            i,f,o,g=sigmoid(i),sigmoid(f),sigmoid(o),np.tanh(g)
            old=c
            c=f*c+i*g
            h=o*np.tanh(c)
            cache.append((z,i,f,o,g,old,np.tanh(c)))
        else:
            h=np.tanh(u)
            cache.append((z,h))
    logits=h@V+a
    p=np.exp(logits-logits.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    if target is None:
        return p
    d=(p-np.eye(10)[target])/len(x)
    dV,da=h.T@d,d.sum(0)
    dh,dc=d@V.T,0
    dW=db=0
    for step in reversed(cache):
        if lstm:
            z,i,f,o,g,old,t=step
            dc=dc+dh*o*(1-t*t)
            du=np.column_stack((dc*g*i*(1-i),dc*old*f*(1-f),dh*t*o*(1-o),dc*i*(1-g*g)))
            dc=dc*f
        else:
            z,h=step
            du=dh*(1-h*h)
        dW=dW+z.T@du
        db=db+du.sum(0)
        dh=(du@W.T)[:,8:]
    return [dW,db,dV,da]

def fit(name):
    rng=np.random.default_rng(42)
    width=H if name=='RNN' else 4*H
    params=[rng.normal(size=(8+H,width))/np.sqrt(H+8),np.zeros(width),
            rng.normal(size=(H,10))/np.sqrt(H),np.zeros(10)]
    m,v=[0]*4,[0]*4
    shuffle=np.random.default_rng(99)
    n,best,history=0,np.inf,[]
    start=time.perf_counter()
    for epoch in range(1,61):
        order=shuffle.permutation(train)
        for k in range(0,len(order),32):
            idx=order[k:k+32]
            n+=1
            for j,g in enumerate(run(params,X[idx],y[idx])):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                params[j]-=.005*m[j]/(1-.9**n)/(np.sqrt(v[j]/(1-.999**n))+1e-8)
        record={}
        for key,idx in [('train',train),('val',val)]:
            p=run(params,X[idx])
            record[key+'_loss']=float(log_loss(y[idx],p))
            record[key+'_accuracy']=float(np.mean(p.argmax(1)==y[idx]))
        history.append(record)
        if record['val_loss']<best:
            best=record['val_loss']
            saved=[w.copy() for w in params]
            chosen=epoch
    elapsed=time.perf_counter()-start
    p=run(saved,X[test])
    pred=p.argmax(1)
    scores=precision_recall_fscore_support(y[test],pred,average='macro')[:3]
    stats=dict(epoch=chosen,seconds=round(elapsed,3),parameters=sum(w.size for w in saved),
               correct=int(sum(pred==y[test])),accuracy=accuracy_score(y[test],pred),
               precision=scores[0],recall=scores[1],f1=scores[2],loss=log_loss(y[test],p))
    print(name,stats)
    return dict(stats=stats,history=history,matrix=confusion_matrix(y[test],pred).tolist(),
                weights=[w.tolist() for w in saved],predictions=pred.tolist())

if __name__=='__main__':
    data={name:fit(name) for name in ['RNN','LSTM']}
    data.update(samples=(X[test]*16).astype(int).tolist(),labels=y[test].tolist(),indices=test.tolist())
    with open('results.json','w') as out:
        json.dump(data,out)
