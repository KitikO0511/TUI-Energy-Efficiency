"""Overenie uloženej predikcie podľa riadka zošita."""
import argparse
import torch
import pandas as pd
from train import ROOT, Regresia, inputs, load

def predict(folder):
    path = ROOT/'results'/folder
    df = load()
    result = pd.read_csv(path/'predictions.csv')
    assert result.row.tolist() == (df.index+2).tolist()
    assert (df.zataz == result.zataz).all()
    assert set(result.split)=={'train','val','test'}
    if folder=='shapes':
        assert result.groupby('kompaktnost').split.nunique().max()==1
    x = inputs(df)
    for name in ('LR','MLP1','MLP2'):
        ck = torch.load(path/(name+'.pt'),map_location='cpu',weights_only=True)
        model = Regresia(x.shape[1],ck['hidden'])
        model.load_state_dict(ck['state'])
        model.eval()
        with torch.no_grad():
            y = model((x-ck['xmu'])/ck['xsd'])*ck['ysd']+ck['ymu']
        assert abs(result[name]-y.flatten().numpy()).max()<1e-5
        result[name]=y.flatten().numpy()
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--row',type=int,default=17)
    parser.add_argument('--split',choices=['random','shapes'],default='random')
    args=parser.parse_args()
    if not 2 <= args.row <= 769:
        parser.error('Riadok musí byť od 2 do 769.')
    print(predict(args.split).iloc[args.row-2])
