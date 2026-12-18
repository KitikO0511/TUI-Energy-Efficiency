"""TUI 01. Spustenie: python train.py"""
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
SEED = 42
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
NAMES = ['kompaktnost','povrch','steny','strecha','vyska','orientacia',
         'zasklenie','rozlozenie','zataz']
ARCH = {'LR':[()], 'MLP1':[(16,), (64,)], 'MLP2':[(16,8),(64,32)]}

class Regresia(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        layers = []
        for h in hidden:
            layers.extend([nn.Linear(width,h), nn.ReLU()])
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width,1))

    def forward(self,x):
        return self.net(x)

def load():
    df = pd.read_excel(ROOT/'data/ENB2012_data.xlsx',
                       usecols=[f'X{i}' for i in range(1,9)]+['Y1'])
    df.columns = NAMES
    assert df.shape == (768,9) and np.isfinite(df.values).all()
    assert not df.iloc[:,:8].duplicated().any()
    return df

def inputs(df):
    # Pevné kódy kategórií. Referenčné hodnoty sú 2 a 0.
    cols = [df[c].values for c in NAMES[:5]+['zasklenie']]
    for name,levels in [('orientacia',range(2,6)),('rozlozenie',range(6))]:
        assert df[name].isin(levels).all()
        cols.extend((df[name]==i).values for i in levels[1:])
    return torch.tensor(np.column_stack(cols),dtype=torch.float32)

def fit(hidden,x,y,tr,va):
    torch.manual_seed(SEED)
    model = Regresia(x.shape[1],hidden)
    criterion = nn.MSELoss()
    history = []
    if not hidden:
        # SVD zvládne aj lineárne závislé stĺpce.
        design = torch.cat([x[tr],torch.ones(len(tr),1)],1).double()
        w = torch.linalg.lstsq(design,y[tr].double(),driver='gelsd',rcond=1e-6).solution
        with torch.no_grad():
            model.net[0].weight.copy_(w[:-1].T)
            model.net[0].bias.copy_(w[-1])
        return model,0,history
    opt = torch.optim.Adam(model.parameters(),lr=0.005)
    train = DataLoader(TensorDataset(x[tr],y[tr]),batch_size=64,shuffle=True)
    valid = DataLoader(TensorDataset(x[va],y[va]),batch_size=64)
    best = float('inf')
    for epoch in range(1,501):
        model.train()
        for a,b in train:
            opt.zero_grad()
            loss = criterion(model(a),b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            mse = sum(criterion(model(a),b).item()*len(b) for a,b in valid)/len(va)
            history.append((epoch,criterion(model(x[tr]),y[tr]).item(),mse))
        if mse < best:
            best,at,state = mse,epoch,deepcopy(model.state_dict())
        if epoch-at >= 60:
            break
    model.load_state_dict(state)
    return model,at,history

def run(df,group):
    out = ROOT/'results'/('shapes' if group else 'random')
    out.mkdir(parents=True,exist_ok=True)
    if group:
        k = df.kompaktnost
        va,te = np.where(k.isin([.86,.69]))[0],np.where(k.isin([.79,.66]))[0]
        tr = np.setdiff1d(df.index,np.r_[va,te])
    else:
        tr,va,te = np.split(np.random.default_rng(SEED).permutation(len(df)),[538,653])
    data = df.copy()
    data['row'] = df.index+2
    for part,ids in zip(['train','val','test'],[tr,va,te]):
        data.loc[ids,'split'] = part
    x = inputs(df)
    y = torch.tensor(df[['zataz']].values,dtype=torch.float32)
    stats = {}
    for key,t in [('x',x),('y',y)]:
        mu,sd = t[tr].mean(0),t[tr].std(0,correction=0)
        assert torch.all(sd>0)
        stats[key+'mu'],stats[key+'sd'] = mu,sd
        t.sub_(mu).div_(sd)
    winners,rows = {},[]
    for name,options in ARCH.items():
        candidates = []
        for hidden in options:
            model,at,hist = fit(hidden,x,y,tr,va)
            tag = '-'.join(map(str,hidden)) or '0'
            if hist:
                curve = pd.DataFrame(hist,columns=['epoch','train','val'])
                curve[['train','val']] = np.sqrt(curve[['train','val']])*stats['ysd'].item()
                curve.to_csv(out/f'curve_{tag}.csv',index=False)
            with torch.no_grad():
                rmse = [((model(x[i])-y[i]).square().mean().sqrt()*stats['ysd']).item() for i in (tr,va)]
            rows.append([name,tag,sum(p.numel() for p in model.parameters()),at,len(hist),*rmse])
            candidates.append((rmse[1],hidden,model))
        winners[name] = min(candidates,key=lambda v:v[0])
    table = pd.DataFrame(rows,columns=['model','hidden','params','best','epochs','train','val'])
    table.to_csv(out/'validation.csv',index=False)
    print(out.name,table,sep='\n')
    metrics = []
    for name,(_,hidden,m) in winners.items():
        torch.save(dict(**stats,hidden=hidden,state=m.state_dict()),out/(name+'.pt'))
        with torch.no_grad():
            data[name] = (m(x)*stats['ysd']+stats['ymu']).numpy().ravel()
        z = data.loc[te,'zataz']
        err = data.loc[te,name]-z
        metrics.append([name,err.abs().mean(),np.sqrt((err**2).mean()),1-(err**2).sum()/((z-z.mean())**2).sum()])
    scores = pd.DataFrame(metrics,columns=['model','MAE','RMSE','R2'])
    print(scores)
    scores.to_csv(out/'test.csv',index=False)
    data.to_csv(out/'predictions.csv',index=False)

if __name__ == '__main__':
    df = load()
    print(df.describe(),df.isna().sum())
    for group in (False,True):
        run(df,group)
