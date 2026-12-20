from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from run import Order, controls, weight, LONG, restore, save

def group():
    model = torch.nn.Linear(2,2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1,2)).sum().backward()
    opt.step()
    return model, torch.nn.Linear(2,2), opt

def test_cpu():
    x = torch.arange(4*16.).reshape(4,8,2)
    c = controls(x,4)
    assert torch.equal(c['shuffle'].sort(1).values,x)
    assert torch.equal(c['shuffle'],controls(x,4)['shuffle'])
    assert torch.equal(c['global_mean'],x.mean(1,keepdim=True).expand_as(x))
    assert (c['wrong_image'] != x).all()
    assert weight('fade',20000)==.5 and weight('fade',80000)==0
    assert abs(weight('fade',50000)-.25)<1e-8 and weight('boost',25000)==1.31
    ds = list(range(31))
    assert torch.equal(Order(ds,0,121).indices[27:],Order(ds,27,121).indices)
    with TemporaryDirectory() as tmp:
        p = Path(tmp)/'test.pt'
        mlp = torch.nn.Linear(2,2)
        arms = {k:group() for k in LONG}
        save(p,dict(list(arms.items())[:2]),mlp,20000,[])
        ck = torch.load(p,weights_only=True)
        ck['depths'] = dict(vanilla=None,dino_12=12)
        torch.save(ck,p)
        assert restore(p,arms,mlp,True)==(20000,[])
        arms['boost'][2].step()
        for k in LONG:
            for v in arms[k][2].state.values():
                assert v['step'].item()==1+int(k=='boost')
        save(p,arms,mlp,50000,[dict(step=50000)])
        assert restore(p,arms,mlp,False)==(50000,[dict(step=50000)])

if __name__=='__main__':
    test_cpu()
    print('CPU checks passed')
