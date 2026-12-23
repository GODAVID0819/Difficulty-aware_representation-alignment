"""Replay an interrupted update stream on CPU with small deterministic fixtures."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import paired as p


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(3,4)])
        self.last = torch.nn.Linear(4,3)

    def forward(self,x,u,y):
        h = self.blocks[0](x.flatten(2).transpose(1,2))
        return self.last(h).transpose(1,2).reshape_as(x)


class IdentityCodec(torch.nn.Module):
    def encode(self,x):
        return x


class Interrupt(Exception):
    pass


class Replay(unittest.TestCase):
    def test_continuation(self):
        train = dict(seed=0,updates=4,global_batch=4,micro_batch=2,accumulate=2,workers=1,
                     prefetch=2,lr=1e-4,wd=0.,eps=1e-8,betas=[.9,.999],clip=1.,ema=.99,
                     block=1,projector_width=4,align={"off":0.,"on":.5},checkpoint_every=1,drop=.1)
        gen = torch.Generator().manual_seed(99)
        rows = [(torch.randint(255,(3,2,2),generator=gen),k) for k in range(16)]
        saver = p.save

        def stop_at_two(c,m,name,state):
            saver(c,m,name,state)
            if state["step"]==2:
                raise Interrupt()

        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), patch.multiple(
                p,denoiser=lambda m:TinyNet(),rae_codec=IdentityCodec, VAE=IdentityCodec,
                build_mlp=lambda *args:torch.nn.Linear(4,3),Images=lambda xs:xs):
            for arm in ("vae_off","rae_on"):
                settings = dict(sig="test",null_label=1000,train=train)
                full = dict(settings,root=Path(d)/"full")
                split = dict(settings,root=Path(d)/"split")
                args = arm,rows,"toy",torch.device("cpu")
                p.train(full,*args)
                with patch.object(p,"save",side_effect=stop_at_two), self.assertRaises(Interrupt):
                    p.train(split,*args)
                p.train(split,*args)
                x,y = [torch.load(p.directory(c,arm)/"ema.pt",weights_only=True) for c in (full,split)]
                torch.testing.assert_close(x["ema"],y["ema"],rtol=0,atol=0)
                for field in ("step","mse","alignment","t_mean","null_rate","grad_norm"):
                    self.assertEqual([r[field] for r in x["history"]],[r[field] for r in y["history"]])


if __name__=="__main__":
    unittest.main()

