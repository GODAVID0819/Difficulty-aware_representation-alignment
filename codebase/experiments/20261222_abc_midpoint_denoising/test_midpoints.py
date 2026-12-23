import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import torch
import driver as job
from sample_midpoints import continuations, endpoints, pack_endpoints, strip
from paths import generator_for, add_noise, reverse_sde


class Check(TestCase):
    def test_against_reference_and_resume(self):
        xs = torch.arange(72,dtype=torch.float32).view(2,3,3,4)*.01
        z = pack_endpoints(xs, -xs)
        def velocity(x,t):
            return x*.1 + t[:,None,None,None]*.02
        def model(x,t,y):
            self.assertTrue((y==1000).all())
            return velocity(x,t)
        seeds = [0,1]
        pairs = [123,2222]
        for t in job.PLAN["noise"]:
            steps,stop = job.PLAN["steps"],job.PLAN["final_noise"]
            result = continuations(z,seeds,pairs,t,model,steps,stop)
            for i in range(len(z)):
                def rng(k):
                    return generator_for("cpu",seeds[i],pairs[i],k)
                ref = reverse_sde(velocity,add_noise(z[i],t,rng(1)),t,steps,stop,rng(2))
                torch.testing.assert_close(result[i],ref,rtol=0,atol=0)
                alone = continuations(z[i:i+1],seeds[i:i+1],pairs[i:i+1],t,model,steps,stop)
                self.assertTrue(torch.equal(alone[0],ref))

    def test_no_target_read(self):
        calls=[]
        def feature(space,i):
            calls.append(i)
            return np.full((2,3,4),i,dtype=np.float32)
        x = endpoints("vae",job.CASES,feature)
        self.assertEqual(len(calls),34)
        self.assertFalse(set(calls) & {q["b"] for q in job.CASES})
        self.assertTrue(torch.equal(x[:,1],(x[:,0]+x[:,2])/2))

    def test_counts_and_corrupt_shard(self):
        tasks = list(job.tasks())
        self.assertEqual(len(tasks),len(set(tasks)))
        self.assertEqual(sum(q[1]!="direct" for q in tasks)*3,1530)
        self.assertEqual(sum(q[1]=="direct" for q in tasks)*3,153)
        with tempfile.TemporaryDirectory() as temp, patch.object(job,"SHARDS",Path(temp)):
            q=tasks[0]
            self.assertFalse(job.valid(q))
            job.write_shard(q,strip(np.zeros((3,256,256,3),dtype=np.uint8)))
            self.assertTrue(job.valid(q))
            job.path(q).write_bytes(b"partial")
            self.assertFalse(job.valid(q))


if __name__ == "__main__":
    main()
