import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
import predict

numcols=predict.numcols
catcols =  predict.catcols
thr = 0.2
#recall for top 15% highest risk predictions
def recallat(y,p,frac=0.15):
    y=np.asarray(y)
    p =  np.asarray(p)
    n = int(frac*len(p))
    top=np.argsort(-p,kind="stable")[:n]
    return float(y[top].sum()/max(y.sum(),1))

#cost formula (4*FN + FP) / n

def costat(y,p,t=thr):
    y = np.asarray(y)
    pred= np.asarray(p)>=t
    fn =  int(((y==1)&(~pred)).sum())
    fp=int(((y==0)&pred).sum())
    return float((4*fn+fp)/len(y))
#gets auc, recall@15, brier and cost together
def evalprobs(y,p):
    return {"auc":round(float(roc_auc_score(y,p)),4),"recall_at_15":round(recallat(y,p),4),"brier":round(float(brier_score_loss(y,p)),4),"cost":round(costat(y,p),4)}


#preprocessing pipeline for logistic, knn and mlp
def makeprep(scale=True,dropcats=()):
    cats= [c for c in catcols if c not in dropcats]
    steps = [("imp",SimpleImputer(strategy="median",add_indicator=True))]
    if scale:
        steps.append(("sc",StandardScaler()))
    cat =  Pipeline([("imp",SimpleImputer(strategy="constant",fill_value="missing")),("oh",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    return ColumnTransformer([("num",Pipeline(steps),numcols),("cat",cat,cats)])
#builds hgb model with ordinal encoding
def makehgb(lr=0.05,iters=300,leaves=31,minleaf=40,l2=1.0,seed=42):
    enc=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=np.nan,encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat",enc,catcols),("num","passthrough",numcols)])
    hgb =  HistGradientBoostingClassifier(categorical_features=list(range(len(catcols))),learning_rate=lr,max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=minleaf,l2_regularization=l2,random_state=seed)
    return Pipeline([("pre",pre),("hgb",hgb)])


#finds k nearest neighbours and removes self if needed

def neighbours(xtr,xq,kmax,selfquery=False):
    kask = kmax+1 if selfquery else kmax
    nn=NearestNeighbors(n_neighbors=kask,algorithm="brute").fit(xtr)
    idx =  nn.kneighbors(xq,return_distance=False)
    if selfquery:
        out=[]
        for i in range(len(xq)):
            row=[j for j in idx[i] if j!=i]
            out.append(row[:kmax])
        idx = np.array(out)
    return idx
#computes knn failure probs for each k in ks
def knnprobs(xtr,ytr,xq,ks):
    ytr =  np.asarray(ytr)
    idx=neighbours(xtr,xq,max(ks))
    cum = np.cumsum(ytr[idx],axis=1)
    res={}
    for k in ks:
        res[k]=cum[:,k-1]/k
    return res

#picks best fixed k using last 20% of train
def bestfixedk(xtr,ytr,ks,frac=0.8):
    cut = int(len(xtr)*frac)
    pr=knnprobs(xtr[:cut],ytr[:cut],xtr[cut:],ks)
    costs = {}
    for k in ks:
        costs[k] =  costat(ytr[cut:],pr[k])
    best=min(ks,key=lambda k:(costs[k],k))
    return best,costs


#fits local-k by picking k_i per training point from loo error
def fitlocalk(xtr,ytr,grid,m=20,r=3):
    ytr = np.asarray(ytr).astype(float)
    idx=neighbours(xtr,xtr,max(grid),selfquery=True)
    cum =  np.cumsum(ytr[idx],axis=1)
    soft = np.stack([cum[:,k-1]/k for k in grid],axis=1)
    err = (soft-ytr[:,None])**2
    local =  err[idx[:,:m]].mean(axis=1)
    ki=np.array(grid)[np.argmin(local,axis=1)]
    sums = cum[np.arange(len(ytr)),ki-1]
    cons = (2*ytr+sums)/(2+ki)
    nn=NearestNeighbors(n_neighbors=r,algorithm="brute").fit(xtr)
    return {"nn":nn,"cons":cons,"ki":ki,"r":r,"idx":idx}
#averages consensus of 3 nearest points for new data

def predictlocalk(model,xq):
    idx =  model["nn"].kneighbors(xq,return_distance=False)
    return model["cons"][idx].mean(axis=1)
