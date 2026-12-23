"""Verify the end-to-end path protocol on CPU with toy data and toy modules."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import ledger
import probe
import summarize


class ToyEncoder:
    def encode(self,x):
        return F.avg_pool2d(x,64).square()
    def decode(self,z):
        return F.interpolate(z.sqrt(),scale_factor=64)


class ToyModel:
    def __call__(self,x,t,labels):
        return torch.zeros_like(x)+labels[:,None,None,None]/1000.
    def forward_features(self,x,t,y,encoder_depths,proj):
        return [x.flatten(2).transpose(1,2) for _ in encoder_depths]


class ToyTeacher:
    def forward_features(self,x):
        return {"x_norm_patchtokens": F.avg_pool2d(x,56).flatten(2).transpose(1,2)}


def classify(x):
    v=x.mean((1,2,3))
    logits=x.new_zeros((len(x),1000))
    logits[:,281]=v
    logits[:,151]=1-v
    return logits


def fixture():
    return dict(denoisers=["vanilla","repa"],signature="test",
                cases=[dict(classes=[281,151],group="fixture",pet_contrast=True,controls=True,
                            masks={"test":[0,1],"random":None})],
                seeds=[3],noise=[.47],grid=[0,.25,.5,.75,1],control_grid=[0,.5,1],
                controls=["patch","radial","slerp","snr","small","label_a","label_b"],
                mask_side=1,mask_grid=2,mask_seed=7,patch_fraction=.32,fraction=.07,
                layers=[1,2],far_distance=3,steps=7,final_noise=.03,batch_limit=6,snr_reference_rms=1.)


class Pipeline(unittest.TestCase):
    def test_round_trip(self):
        cfg=fixture()
        rng=torch.Generator().manual_seed(1)
        src=torch.rand((2,3,256,256),generator=rng)*.5+.3
        src[1]*=.65
        codec=ToyEncoder()
        net=ToyModel()
        classifier=(classify,lambda x:x,[str(i) for i in range(1000)])
        with tempfile.TemporaryDirectory() as tmp, patch.object(ledger,"ROOT",Path(tmp)):
            self.assertFalse(ledger.completed(cfg))
            for task in ledger.tasks(cfg):
                args=probe.build_inputs(cfg,task,src,codec.encode(src),codec)
                entries,z,labels,starts,raw,alt,fields=args
                layers=probe.probe_layers(cfg,task,net,ToyTeacher(),z,raw)
                out=probe.denoise(cfg,task,net,z,labels,starts,entries)
                actual=codec.decode(out.abs()).clamp(0,1)
                for key,im in alt.items():
                    actual[entries.index(key)]=im
                data=probe.measurements(cfg,task,entries,z,out,labels,starts,actual,fields,classifier,src[0])
                if task[-1]:
                    self.assertEqual(len(layers),10)
                    self.assertTrue(all(abs(d["snr"]-(.53/.47)**2)<1e-6 for d in data if d["path"]=="snr"))
                    self.assertEqual(data[entries.index(("label_a",.5))]["label"],281)
                    self.assertFalse(torch.equal(out[entries.index(("label_a",.5))],out[entries.index(("label_b",.5))]))
                    torch.testing.assert_close(out[0],out[entries.index(("slerp",0))])
                    torch.testing.assert_close(out,probe.denoise(dict(cfg,batch_limit=len(z)),task,net,z,labels,starts,entries))
                else:
                    self.assertEqual(data[entries.index(("pixels",.5))]["blend_error"],0)
                ledger.save(cfg,task,probe.strip_bytes(actual),data,layers)
                self.assertTrue(ledger.read(cfg,task))
            self.assertTrue(ledger.completed(cfg))
            report=summarize.summarize(cfg)
            self.assertEqual(report["layers"],20)
            from plates import plate
            plate(cfg,0,3,.47,Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob("p0-*.png"))),8)
            with (Path(tmp)/"results/deltas.csv").open() as f:
                table=list(csv.DictReader(f))
            self.assertTrue(any(x["model"]=="repa" and x["reference"]=="vanilla" and float(x["gap"])==0 for x in table))
            ledger.path(cfg,task).with_suffix(".png").write_bytes(b"corrupt")
            self.assertFalse(ledger.completed(cfg))
            self.assertEqual(summarize.summarize(cfg,True)["verified"],2)
            self.assertEqual([t for t in ledger.tasks(cfg) if not ledger.read(cfg,t)],[task])


if __name__=="__main__":
    unittest.main()

