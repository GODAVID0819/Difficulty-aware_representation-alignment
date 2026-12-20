"""Run from repo root with python -B hpc/torch/schedule/test_cpu_schedule.py."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from omegaconf import OmegaConf

import experiment as ex
from intervention import backward as previous_backward
from patch_flow.models.pf_transformer_repa import REPAPatchForcingDiT


def check():
    torch.set_num_threads(2)
    torch.manual_seed(53)
    t = torch.tensor([[0., .25, .50, .75], [.5, .75, 1., .75]])
    for key, raw in [('high',1-t), ('mid',4*t*(1-t)), ('low',t),
                     ('high_only',(t<.5).float()), ('uniform',torch.ones_like(t))]:
        w = ex.patch_weights(key,t)
        torch.testing.assert_close(w,raw/raw.mean())
        torch.testing.assert_close(w.mean(),torch.tensor(1.))
    assert ex.patch_weights('high_only',torch.ones_like(t)).sum()==0
    for name, cutoff in ex.CUTOFF.items():
        assert ex.coefficient(name,20000)==.5
        assert ex.coefficient(name,cutoff+1)==0
        if cutoff > 20000:
            assert ex.coefficient(name,cutoff)==0
            assert abs(ex.coefficient(name,(cutoff+20000)//2)-.25)<1e-7
    assert all(ex.coefficient(k,50000)==0 for k in ex.CUTOFF)
    data=list(range(127))
    assert torch.equal(ex.Order(data,0,330).indices[123:],ex.Order(data,123,330).indices)

    params=dict(OmegaConf.load(ex.DEPTH/'reference.yaml').model.params)
    params.update(hidden_size=32,num_heads=4,projector_dim=48,z_dim=32,encoder_depth=12)
    model=REPAPatchForcingDiT(**params)
    xt, ut = torch.randn(2,4,32,32), torch.randn(2,4,32,32)
    inputs=(xt,ut,torch.rand(2,256),torch.tensor([0,1]))
    tokens=torch.randn(2,256,32)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    previous_backward(model,inputs,tokens,False,.5)
    opt.step()
    opt.zero_grad(set_to_none=True)
    other=deepcopy(model)
    torch.manual_seed(71)
    old,_=previous_backward(other,inputs,tokens,True,.5)
    torch.manual_seed(71)
    new,_=ex.backward(model,inputs,tokens,'uniform',.5,True)
    torch.testing.assert_close(old,new,rtol=0,atol=0)
    for x,y in zip(model.parameters(),other.parameters(),strict=True):
        if x.grad is not None or y.grad is not None:
            torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
    for name in (*ex.NOISE,*ex.CUTOFF):
        model.zero_grad(set_to_none=True)
        lam=ex.coefficient(name,25000)
        values,diag=ex.backward(model,inputs,tokens if lam else None,name,lam,True)
        assert torch.isfinite(values).all()
        assert (model.projector[0].weight.grad is not None)==bool(lam)
        if lam:
            assert abs(diag['patch_mean']-1)<1e-6
            assert diag['align_grad']>0 and diag['b4_align_grad']>0
        assert not model.blocks[3]._forward_hooks and not model.blocks[11]._forward_hooks
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'training.pt'
        mlp=nn.Linear(16,32)
        ex.save(path,{'dino_12':(model,other,opt)},mlp,20000,[])
        src=torch.load(path,weights_only=True)
        src['depths']=dict(vanilla=None,dino_12=12)
        torch.save(src,path)
        arms={}
        for key in ex.CUTOFF:
            m=deepcopy(model)
            arms[key]=m,deepcopy(other),torch.optim.AdamW(m.parameters())
        assert ex.restore(path,arms,mlp,True)==(20000,[])
        m,_,o=arms['stop20']
        o.zero_grad(set_to_none=True)
        ex.backward(m,inputs,None,'stop20',0.,False)
        o.step()
        assert not torch.equal(m.x_embedder.proj.weight,arms['medium50'][0].x_embedder.proj.weight)
        assert min(int(v['step']) for v in arms['fast30'][2].state.values())==1
        assert max(int(v['step']) for v in arms['fast30'][2].state.values())==1
        ex.save(path,arms,mlp,20001,[dict(step=20001)])
        assert ex.restore(path,arms,mlp,False)==(20001,[dict(step=20001)])
    pri=json.loads(ex.PRIOR.read_text())
    report=ex.report_fid({'stop20':78.},100000,10000,pri)
    assert report['minus_vanilla']['stop20']<0 and report['historical_job']==27083726
    assert 'historical_job' not in ex.report_fid({'uniform':4.,'high':3.},2,64,None)
    print('PASS: weights, cutoffs, order, PFT gradients, checkpoint fork/resume, FID references')


if __name__=='__main__':
    check()
