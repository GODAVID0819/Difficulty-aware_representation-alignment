from pathlib import Path
import tempfile
import unittest
import torch
from torch.nn import functional as F
import book
from edits import scenes, make_edits
from probe import probe, measure


class Oracle:
    def encode(self,x):
        return F.avg_pool2d(x,8)
    def decode(self,z):
        return F.interpolate(z,scale_factor=8)
    def __call__(self,x,t,y):
        assert y.eq(1000).all()
        return torch.zeros_like(x),None


class Test(unittest.TestCase):
    def test_lengths(self):
        c = book.config()
        rgb,roi = scenes(c,torch.rand(3,256,256),"disk",3)
        for dims in [(3,4,32,32),(3,768,16,16)]:
            z = torch.randn(dims)
            for mask in [roi,None]:
                out = make_edits(z,1,2,mask)
                torch.testing.assert_close(out[[0,1,6]],z)
                for k in [1,6]:
                    norms = (out[k:k+5]-z[0]).flatten(1).norm(dim=1)
                    torch.testing.assert_close(norms,norms[0].expand_as(norms),rtol=2e-5,atol=1e-6)
                    for j in (3,4):
                        torch.testing.assert_close(out[k+j].norm(),out[k].norm(),rtol=2e-5,atol=1e-6)
        ideal = rgb[[0]+[1]*5+[2]*5]
        r = measure(rgb,roi,ideal,ideal,ideal,"direct","none",0.)
        self.assertAlmostEqual(r[1]["red_dx"],16.,places=3)
        self.assertEqual(r[1]["outside_rmse"],0.)
        self.assertEqual(r[6]["rgb_projection"],1.)
        self.assertEqual(r[6]["relative_error"],0.)

    def test_ledger(self):
        c = dict(book.config(),steps=3,models=["fake"],classes=[283],noise=[.55],seeds=[0],scenes=["disk"])
        rgb,roi = scenes(c,torch.rand(3,256,256),"disk",0)
        with tempfile.TemporaryDirectory() as d:
            c["root"] = Path(d)
            job = next(book.tasks(c))
            rows,png = probe(c,Oracle(),Oracle(),rgb,roi,0,0,.55)
            book.store(c,job,rows,png)
            self.assertEqual(rows,book.read(c,job))
            book.report(c)
            book.path(c,job).with_suffix(".png").write_bytes(png[:-1])
            self.assertIsNone(book.read(c,job))


if __name__ == "__main__":
    unittest.main()
