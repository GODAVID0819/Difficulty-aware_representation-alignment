"""Small deterministic checks independent of the trained encoders."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
import unittest
import numpy as np

from compare import exact_joint
from retrieve import geometry, search, squared_distances


class RetrievalTest(unittest.TestCase):
    def test_projection_is_not_residual(self):
        x = np.array([[-1., 0.], [0., 0.], [1., 0.], [0., 2.]])
        d,_ = squared_distances(x)
        np.testing.assert_allclose(geometry(d,0,1,2), (0., .5))
        np.testing.assert_allclose(geometry(d,0,3,2), (1., .5))
        np.testing.assert_allclose(geometry(d,0,0,2), (.5, 0.))
        np.testing.assert_allclose(geometry(d,0,2,2), (.5, 1.))

    def test_nearest_match_excludes_endpoints(self):
        x = np.random.default_rng(4).normal(size=(11,3,3,2))
        ids = np.array([1,2,4,5,8,10])
        d,_ = squared_distances(x)
        winners = search(d,ids)
        self.assertEqual(len(winners),len(ids)*(len(ids)-1)//2)
        for row in winners:
            a,b,c = [row[k] for k in "abc"]
            candidates = [i for i in ids if i not in (a,c)]
            errors = [np.linalg.norm(x[i]-.5*(x[a]+x[c])) for i in candidates]
            self.assertEqual(b,candidates[np.argmin(errors)])
            self.assertAlmostEqual(row["r"],min(errors)/np.linalg.norm(x[a]-x[c]))

    def test_joint_against_exhaustive_vectors(self):
        rng = np.random.default_rng(32)
        for n in [3,5,9,17]:
            xs = [rng.normal(size=(n,k)) for k in (4,6,11)]
            ds = [squared_distances(x)[0] for x in xs]
            lower = np.zeros((n,n))
            for d in ds:
                w = search(d,np.arange(n))
                idx = w["a"],w["c"]
                lower[idx] = np.maximum(lower[idx],w["r"])
            def worst(a,b,c):
                return max(np.linalg.norm(x[b]-.5*(x[a]+x[c])) / np.linalg.norm(x[a]-x[c])
                           for x in xs)
            expected = min((worst(a,b,c),(a,b,c)) for a,c in combinations(range(n),2)
                           for b in range(n) if b not in (a,c))
            with redirect_stdout(StringIO()):
                triple,value = exact_joint(ds,lower,np.inf)
            self.assertEqual(expected[1],triple)
            self.assertAlmostEqual(expected[0],value)


if __name__ == "__main__":
    unittest.main()
