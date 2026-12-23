"""Functional checks independent of the cluster, network and pretrained weights."""
import tempfile
import unittest
from pathlib import Path
import torch
import paired as p


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = torch.nn.Linear(3,4)
        self.final = torch.nn.Linear(4,3)

    def forward(self,x,u,y):
        h = self.block(x.flatten(2).transpose(1,2))
        return self.final(h).transpose(1,2).reshape_as(x)


class Check(unittest.TestCase):
    def test_gradient(self):
        torch.manual_seed(0)
        net = Tiny()
        head = torch.nn.Linear(4,3)
        tap = []
        net.block.register_forward_hook(lambda m,x,out:tap.append(out))
        z,eps = torch.randn(2,2,3,4,4)
        t = torch.rand(2)
        a = net.block.weight
        b = net.final.weight
        x = z.lerp(eps,t[:,None,None,None])
        ref = torch.autograd.grad((net(x,t,None)-(eps-z)).square().mean(),(a,b))
        for w in (0.,.5):
            loss,dmse,align = p.objective(net,head,tap,z,z,None,t,eps,w)
            grads = torch.autograd.grad(loss,(a,b))
            torch.testing.assert_close(grads[1],ref[1])
            if w:
                self.assertGreater((grads[0]-ref[0]).norm().item(),.001)
            else:
                torch.testing.assert_close(grads[0],ref[0])
            self.assertFalse(tap)

    def test_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            c = dict(root=Path(d),sig="test",train={"updates":3})
            m = "test"
            for k in range(2):
                p.save(c,m,f"resume{k}.pt",dict(step=k+1,data="test",x=torch.randn(4)))
            self.assertEqual(p.restore(c,m,"test")["step"],2)
            file = p.directory(c,m)/"resume1.pt"
            with file.open("r+b") as f:
                f.write(b"123")
            self.assertEqual(p.restore(c,m,"test")["step"],1)
            p.save(c,m,"ema.pt",dict(step=3,data="test",x=torch.rand(4)))
            self.assertEqual(p.receipt(c,m,"ema.pt",deep=True)["step"],3)


if __name__ == "__main__":
    unittest.main()

