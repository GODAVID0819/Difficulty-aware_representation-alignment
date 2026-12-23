"""Reduced-width real PFT checks. No external checkpoints or CUDA required."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from omegaconf import OmegaConf
import ablate as a
from patch_flow.models.pf_transformer_repa import REPAPatchForcingDiT


def check():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    for step in (20000,20001,25000,30000,35000,49999,50000,75000,100000):
        for k in ('fixed','stop20','medium50'):
            w4,w12 = a.base.schedule('dual_low',a.loss_point(k,step))
            expected = .25 if k=='fixed' or step==20000 else 0.
            if k=='medium50' and 20000<step<50000:
                expected=.125*(1+math.cos(math.pi*(step-20000)/30000))
            assert w4==.5 and abs(w12-expected)<1e-12
    params=dict(OmegaConf.load(a.base.DEPTH/'reference.yaml').model.params)
    params.update(hidden_size=32,num_heads=4,projector_dim=48,z_dim=32)
    net=REPAPatchForcingDiT(**params)
    device=torch.device('cpu')
    inputs=(torch.randn(2,4,32,32),torch.randn(2,4,32,32),torch.rand(2,256),torch.tensor([2,3]))
    teacher=torch.randn(2,256,32)
    model,ema,opt=a.base.make_group(net,'dual_low',device)
    a.base.backward(model,'dual_low',20000,inputs,teacher)
    opt.step()
    with TemporaryDirectory() as td:
        src=Path(td)
        a.base.save(src,{'dual_low':(model,ema,opt)},20000,[],2025)
        (src/'training.pt').rename(src/'training-20000.pt')
        for phase,names in a.PHASES.items():
            folder=src/phase
            folder.mkdir()
            groups,start,history=a.load_groups(src,folder,net,names,2025,device)
            assert start==20000 and not history
            for k,(m,e,o) in groups.items():
                torch.testing.assert_close(m.late_head[0].weight,model.late_head[0].weight)
                torch.testing.assert_close(e.projector[0].weight,ema.projector[0].weight)
                assert all(float(x['step'])==1 for x in o.state.values())
                for s in (20001,35000,50000,100000):
                    o.zero_grad(set_to_none=True)
                    val=a.base.backward(m,'dual_low',a.loss_point(k,s),inputs,teacher)
                    assert torch.isfinite(val).all()
                    assert m.projector[0].weight.grad is not None
                    assert (m.late_head[0].weight.grad is not None)==(k=='fixed' or k=='medium50' and s<50000)
                    o.step()
            a.base.save(folder,groups,51000,[dict(step=51000)],2025)
            loaded,s,h=a.load_groups(src,folder,net,names,2025,device)
            assert s==51000 and h==[dict(step=s)]
            for k in names:
                torch.testing.assert_close(loaded[k][0].projector[0].weight,groups[k][0].projector[0].weight)
            try:
                a.load_groups(src,folder,net,names,1002025,device)
            except ValueError:
                pass
            else:
                raise AssertionError('cross-seed resume accepted')
    print('PASS: coefficients, forked model/EMA/AdamW, deep and shallow gradients, resume, seed guard')


if __name__=='__main__':
    check()
