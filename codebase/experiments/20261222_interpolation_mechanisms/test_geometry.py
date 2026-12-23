"""Pure synthetic fixtures, no checkpoint or image inference."""
import unittest
import torch
from geometry import (interpolate, translate_pair, local_edit, square_mask, spill, rms,
                      matched_time, coupled_sde, layer_stats)
from paths import reverse_sde, add_noise


class Operations(unittest.TestCase):
    def test_arcs(self):
        a,b = torch.tensor([1.,0]),torch.tensor([0.,3])
        grid = [0.,.25,.5,.75,1.]
        for method in ("linear","radial","slerp"):
            x = interpolate(a,b,grid,method)
            torch.testing.assert_close(x.flip(0),interpolate(b,a,grid,method))
            self.assertTrue(torch.equal(x[[0,-1]],torch.stack([a,b])))
            if method!="linear":
                torch.testing.assert_close(x.norm(dim=1),torch.linspace(1.,3.,5))
        torch.testing.assert_close(interpolate(a,b,grid,"slerp")[2],torch.full((2,),2**.5))
        torch.testing.assert_close(interpolate(a,3*a,grid,"slerp"),interpolate(a,3*a,grid,"linear"))
        with self.assertRaises(ValueError):
            interpolate(a,-a,grid,"slerp")

    def test_spatial(self):
        x=torch.zeros(3,12,12)
        x[:,5,6]=1
        y=translate_pair(x,4)
        self.assertEqual(y[0,0].argmax(),5*12+4)
        self.assertEqual(y[1,0].argmax(),5*12+8)
        for res in (6,12):
            field=torch.ones((3,res,res))
            m=square_mask(3,0,1,1,"cpu")
            edit=local_edit(0*field,field,m,.4)
            self.assertEqual(edit.count_nonzero(),field.numel()//9)
            torch.testing.assert_close(spill(edit,m),torch.tensor([.4,0,0]))
            torch.testing.assert_close(spill(field,m),torch.tensor([1.,1.,8/9]))

    def test_coupled(self):
        def rng(k):
            return torch.Generator().manual_seed(k)
        def vel(x,t):
            return .3*x + t[:,None,None,None]
        z=torch.randn((5,3,6,6),generator=rng(1))
        times=matched_time(rms(z),2.7)
        torch.testing.assert_close((((1-times)/times)*rms(z))**2,torch.full_like(times,2.7))
        out=coupled_sde(vel,z,times,13,.02,rng(2),rng(3))
        for i,t in enumerate(times.tolist()):
            noisy=add_noise(z[i:i+1],t,rng(2))
            ref=reverse_sde(vel,noisy,t,13,.02,rng(3))
            torch.testing.assert_close(out[i:i+1],ref)
        duplicate=z[[0,0]]
        result=coupled_sde(vel,duplicate,.38,9,.03,rng(2),rng(3))
        self.assertTrue(torch.equal(result[0],result[1]))

    def test_representation(self):
        x=torch.randn(2,16,7,generator=torch.Generator().manual_seed(0))
        y=interpolate(*x,[0.,.5,1.],"linear")
        reference=torch.cat([y,y],-1)+5
        scores=layer_stats(y,[0.,.5,1.],reference,3)
        torch.testing.assert_close(scores[:,0],torch.zeros(3))
        torch.testing.assert_close(scores[:,2],torch.ones(3))
        from metrics.spatial_metrics import metric_lds
        torch.testing.assert_close(scores[:,1],metric_lds(y,4,4,far_dist=3))

if __name__=="__main__":
    unittest.main()

