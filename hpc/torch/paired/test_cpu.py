"""CPU checks with a small 12-block PFT and no external data."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import torch
from omegaconf import OmegaConf

import paired as p
from patch_flow.models.pf_transformer_repa import REPAPatchForcingDiT
from patch_flow.repa import repa_loss, select_patch_mask
from intervention import backward as baseline_backward


def check():
    torch.set_num_threads(2)
    torch.manual_seed(2025)
    device=torch.device('cpu')
    params=dict(OmegaConf.load(p.DEPTH/'reference.yaml').model.params)
    params.update(hidden_size=32,num_heads=4,projector_dim=48,z_dim=32)
    net=REPAPatchForcingDiT(**params)
    inputs=(torch.randn(2,4,32,32), torch.randn(2,4,32,32),torch.rand(2,256),torch.tensor([2,3]))
    teacher=torch.randn(2,256,32)
    arms={k:p.make_group(net,k,device) for k in p.ALL}
    assert p.schedule('dual_low',20000)==(.5,.25)
    assert abs(p.schedule('dual_low',25000)[1]-.125)<1e-7
    assert p.schedule('dual_low',30000)==(.5,0.)
    assert p.schedule('low_fast30',30000)==(0.,0.)
    assert p.schedule('fast30',20000)==(0.,.5)
    assert p.schedule('uniform4',100000)==(.5,0.)
    order=p.Order(list(range(127)),0,336,2025)
    assert torch.equal(order.indices[112:],p.Order(order.data,112,336,2025).indices)
    assert not torch.equal(order.indices,p.Order(order.data,0,336,1002025).indices)
    mask,_=select_patch_mask(torch.randn(2,1,32,32),2,'hard')
    assert (mask.sum(1)==64).all()
    student=torch.randn_like(teacher)
    per=-torch.nn.functional.cosine_similarity(student,teacher,dim=-1)
    torch.testing.assert_close(repa_loss(student,teacher,mask,'selected',uniform_share=.75),
                               (per*(.75+mask.float())).mean())
    for k,(model,ema,opt) in arms.items():
        if k in p.DUAL:
            assert model.projector[0].weight.data_ptr()!=model.late_head[0].weight.data_ptr()
        for step in (1,20000,25000,30000,50000):
            if k in ('fast30','uniform4') or (k=='low_fast30' and step>=30000):
                other=deepcopy(model)
                other.zero_grad(set_to_none=True)
                w=sum(p.schedule(k,step))
                torch.manual_seed(844)
                old,_=baseline_backward(other,inputs,teacher if w else None,False,w)
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(844)
            vals=p.backward(model,k,step,inputs,teacher)
            if k in ('fast30','uniform4') or (k=='low_fast30' and step>=30000):
                for a,b in zip(model.parameters(),other.parameters(),strict=True):
                    torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
            assert torch.isfinite(vals).all() and not model.blocks[11]._forward_hooks
            assert (model.projector[0].weight.grad is not None)==bool(sum(p.schedule(k,step)))
            if k in p.DUAL:
                assert (model.late_head[0].weight.grad is not None)==(step<30000)
            opt.step()
    with TemporaryDirectory() as d:
        out=Path(d)
        p.save(out,arms,50000,[{'step':50000}],2025)
        os.link(out/'training.pt',out/'training-50000.pt')
        restored,start,hist=p.load_arms(out,net,2025,device)
        assert start==50000 and tuple(restored)==p.ALL
        for k in arms:
            for a,b in zip(arms[k][0].parameters(),restored[k][0].parameters(),strict=True):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
        p.save(out,{k:arms[k] for k in p.LONG},51000,hist,2025)
        assert p.load_arms(out,net,2025,device)[1]==51000
        assert torch.load(out/'training-50000.pt',weights_only=True)['step']==50000
    print('PASS: PFT gradients, cutoffs, independent heads, Hard-W mask, seed order and restart')


if __name__=='__main__':
    check()
