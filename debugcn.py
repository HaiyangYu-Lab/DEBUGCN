"""Fixed FC+2D DeBUGCN adaptation for CIFAR-10 ResNet-18 weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_auc_score
from torch import nn


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('benign','positive','split','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    return p.parse_args(argv)


def fingerprint(state):
    h = hashlib.sha256()
    for name,w in sorted(state.items()):
        header = json.dumps([name,list(w.shape),str(w.dtype)],separators=(',',':'))
        h.update(header.encode()+b'\0')
        h.update(w.contiguous().numpy().tobytes())
    return h.hexdigest()


def fc_features(w):
    def nodes(values, output):
        ones = torch.ones_like(values[...,0])
        return torch.stack((ones,ones*output,values.mean(-1),values.amin(-1),values.amax(-1)),-1)
    return torch.cat((nodes(w.transpose(1,2),0),nodes(w,1)),1)


def bipartite(x, w):
    left,right = x.split([w.size(2),w.size(1)],dim=1)
    return torch.cat((w.transpose(1,2)@right,w@left),1)


def grid(x):
    # Each plane is a four-neighbour grid. Only centres link across planes.
    a = x.view(len(x),-1,7,7,x.size(-1))
    y = torch.zeros_like(a)
    y[:,:,1:] += a[:,:,:-1]
    y[:,:,:-1] += a[:,:,1:]
    y[:,:,:,1:] += a[:,:,:,:-1]
    y[:,:,:,:-1] += a[:,:,:,1:]
    y[:,1:,3,3] += a[:,:-1,3,3]
    y[:,:-1,3,3] += a[:,1:,3,3]
    return y.flatten(1,3)


class Layer(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.neighbor = nn.Linear(width,64)
        self.root = nn.Linear(width,64,bias=False)

    def forward(self,x,neighbors):
        return (self.neighbor(neighbors)+self.root(x)).relu()


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.ModuleList(Layer(w) for w in (5,64,64))
        self.conv = nn.ModuleList(Layer(w) for w in (1,64,64))
        self.head = nn.Linear(128,2)

    def forward(self,w,kernel):
        a = fc_features(w)
        b = kernel.reshape(len(w),-1,1)
        for layer in self.fc:
            a = layer(a,bipartite(a,w))
        for layer in self.conv:
            b = layer(b,grid(b))
        return self.head(torch.cat((a.mean(1),b.mean(1)),1))


def load_group(rows,folders,seen):
    if {r['label'] for r in rows}!={0,1}:
        raise ValueError('Each split needs both classes')
    weights,kernels,labels = [],[],[]
    for r in rows:
        path = folders[r['label']]/f"{int(r['id'])}.pth"
        state = torch.load(path,weights_only=True,map_location='cpu')
        digest = fingerprint(state)
        if digest != r.get('sha256',digest):
            raise ValueError('Checkpoint fingerprint mismatch')
        w,k = state['fc.weight'].float(),state['conv1.weight'].float()
        if w.shape!=(10,512) or k.shape!=(64,3,7,7) or not (w.isfinite().all() and k.isfinite().all()):
            raise ValueError('Expected finite ResNet-18 graph inputs')
        graph = fingerprint({'fc':w,'conv':k})
        if graph in seen:
            raise ValueError('Repeated graph across or within splits')
        seen.add(graph)
        r.update(sha256=digest,graph=graph)
        weights.append(w.clone())
        kernels.append(k.clone())
        labels.append(r['label'])
    return torch.stack(weights),torch.stack(kernels),torch.tensor(labels)


def threshold(y,scores):
    p,r,t = precision_recall_curve(y,scores)
    f = 2*p*r/np.maximum(p+r,1e-15)
    return float(t[np.argmax(f[:-1])])


def main():
    args = parse()
    torch.manual_seed(42)
    groups = json.loads(args.split.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    seen = set()

    def load(name):
        data = load_group(groups[name],(args.benign,args.positive),seen)
        return tuple(v.to(args.device) for v in data)

    train = load('train')
    val = load('validation')
    net = Detector().to(args.device)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.StepLR(opt,2,gamma=.7)
    for epoch in range(20):
        losses = []
        for idx in torch.randperm(len(train[2])).split(24):
            opt.zero_grad(set_to_none=True)
            logits = net(train[0][idx],train[1][idx])
            loss = nn.functional.cross_entropy(logits,train[2][idx])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            opt.step()
            losses.append(loss.item())
        scheduler.step()
        print(epoch+1,np.mean(losses),flush=True)

    @torch.no_grad()
    def score(data):
        w,k,y = data
        values = torch.cat([net(a,b).softmax(1)[:,1] for a,b in zip(w.split(24),k.split(24))])
        return y.tolist(),values.tolist()

    net.eval()
    y,v = score(val)
    cut = threshold(y,v)
    torch.save(dict(model=net.state_dict(),threshold=cut),args.output/'detector.pt')
    with (args.output/'validation.json').open('x') as out:
        json.dump(dict(scores=v,threshold=cut,auc=float(roc_auc_score(y,v))),out,allow_nan=False)
    labels,scores = score(load('test'))
    pred = np.array(scores)>=cut
    metrics = dict(auc=float(roc_auc_score(labels,scores)),f1=float(f1_score(labels,pred)),
                   confusion=confusion_matrix(labels,pred).tolist())
    with (args.output/'report.json').open('x') as out:
        json.dump(dict(groups=groups,scores=scores,metrics=metrics,threshold=cut),out,allow_nan=False)
    print(metrics)


if __name__ == '__main__':
    main()
