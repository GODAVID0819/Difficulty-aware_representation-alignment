"""Cross-evaluate a fixed A,B,C. Find the exact lowest worst normalized midpoint error."""
import math
import numpy as np

from retrieve import csv_bytes, geometry, save
from examples import CACHE, OUT, SAMPLES, SPACES, check


def vector_scores(d, triples):
    a,b,c = triples.T
    return geometry(d,a,b,c)[0]


def exact_joint(distances, lower, upper):
    """For fixed A,C, max of the independent minima is a lower bound on the joint score."""
    checked = 0
    best = upper
    triple = None
    for a in range(len(lower)-1):
        for c in np.flatnonzero(lower[a,a+1:] <= best) + a + 1:
            checked += 1
            # Test first in the space with the least favorable nearest neighbor.
            possible = None
            for d in distances[::-1]:
                cutoff = (2*best**2+.5)*d[a,c]
                if possible is None:
                    possible = np.flatnonzero(d[a]+d[c] <= np.nextafter(cutoff, np.inf))
                    possible = possible[(possible!=a)&(possible!=c)]
                else:
                    inside = d[a,possible]+d[c,possible] <= np.nextafter(cutoff,np.inf)
                    possible = possible[inside]
                if not len(possible):
                    break
            if len(possible):
                worst = np.maximum.reduce([geometry(d,a,possible,c)[0] for d in distances])
                j = worst.argmin()
                if worst[j] <= best:
                    best = worst[j]
                    triple = a, int(possible[j]), int(c)
    print("joint search", checked,"pairs considered after bounding",best,triple)
    return triple, best


def common_class():
    groups = {}
    for i, row in enumerate(SAMPLES):
        groups.setdefault(row["label"],[]).append(i)
    candidates = []
    for group in groups.values():
        assert len(group) == 3
        for b in group:
            a,c = sorted(set(group)-{b})
            candidates.append((a,b,c))
    return np.array(candidates)


def describe(ds, group, a,b,c):
    row = dict(group=group,a=int(a),b=int(b),c=int(c))
    for key, i in zip("abc",(a,b,c)):
        row[key+"_name"] = SAMPLES[i]["name"]
    for name,d in zip(SPACES,ds):
        r, t = geometry(d,a,b,c)
        dist = d[a]+d[c]
        dist[[a,c]]=np.inf
        row[name+"_r"] = float(r)
        row[name+"_alpha"] = float(t)
        row[name+"_rank"] = int((dist < dist[b]).sum()+1)
    row["max_r"] = max(row[m+"_r"] for m in SPACES)
    return row


def joint(ds, subset):
    """Tighten an initial bound using every model's independent nearest B for every A,C."""
    n=len(ds[0])
    lower = np.zeros((n,n))
    best = np.inf
    triplet = None
    common = 0
    first = np.full((n,n),-1, dtype=np.int32)
    agreed = np.zeros((n,n), dtype=bool)
    for k, space in enumerate(SPACES):
        winners = np.load(CACHE/space/"winners.npy",mmap_mode="r")
        assert len(winners)==n*(n-1)//2
        for block in np.array_split(winners,64):
            a,b,c = (block[z] for z in "abc")
            if not k:
                first[a,c] = b
                agreed[a,c] = True
            else:
                agreed[a,c] &= first[a,c] == b
            lower[a,c] = np.maximum(lower[a,c],block["r"])
            scores = np.maximum.reduce([geometry(d,a,b,c)[0] for d in ds])
            i = scores.argmin()
            if scores[i] < best:
                best = scores[i]
                triplet = int(a[i]),int(b[i]),int(c[i])
    common = int(agreed.sum())
    print("shared nearest",common,"/",n*(n-1)//2,flush=True)
    choice, score = exact_joint(ds,lower,np.nextafter(best,np.inf))
    if choice is not None and score <= best:
        triplet = choice
    results = [describe(ds,"joint",*triplet)]
    if common:
        i,j = np.nonzero(agreed)
        same_winner = [describe(ds,"unanimous",a,first[a,c],c) for a,c in zip(i,j)]
        same_winner.sort(key=lambda r:r["max_r"])
        save(OUT/"unanimous.csv", csv_bytes(same_winner))
        results.append(same_winner[0])
    for i,key in enumerate(SPACES):
        entry = np.load(CACHE/key/"winners.npy",mmap_mode="r")[0]
        results.append(describe(ds,key+"_first",*[int(entry[z]) for z in "abc"]))
    for scope,ids in subset.items():
        best = np.inf
        pick = None
        for i,a in enumerate(ids[:-1]):
            cs = ids[i+1:]
            squared = np.maximum.reduce([(d[a,ids]+d[np.ix_(cs,ids)]) / d[a,cs,None]
                                         for d in ds])
            squared[:,i]=np.inf
            squared[np.arange(len(cs)), i+1+np.arange(len(cs))]=np.inf
            j,k = np.unravel_index(squared.argmin(),squared.shape)
            if squared[j,k]<best:
                best=squared[j,k]
                pick=a,ids[k],cs[j]
        results.append(describe(ds,scope,*pick))
    return results


def main():
    ds = [np.load(CACHE/k/"dist2.npy") for k in SPACES]
    label = np.array([int(r["label"]) for r in SAMPLES])
    subsets = {k:np.flatnonzero((label>=lo)&(label<=hi)) for k,lo,hi in
               (("dogs",151,268),("cats",281,285))}
    rows = joint(ds,subsets)
    triples = common_class()
    scores = np.stack([vector_scores(d,triples) for d in ds],axis=1)
    rows += [describe(ds,"same_class",*triples[scores.max(axis=1).argmin()])]
    rows += [describe(ds,k+"_same_class",*triples[scores[:,i].argmin()]) for i,k in enumerate(SPACES)]
    for row in rows:
        print(row,flush=True)
        for key in SPACES:
            triplet = tuple(row[z] for z in "abc")
            r,alpha,rank = check(triplet,key)
            assert math.isclose(r,row[key+"_r"]) and rank == row[key+"_rank"]
    save(OUT/"cross.csv",csv_bytes(rows))
    same = [describe(ds,"same_class",*triples[i]) for i in np.argsort(scores.max(axis=1))]
    save(OUT/"same_class.csv",csv_bytes(same))


if __name__=="__main__":
    main()
