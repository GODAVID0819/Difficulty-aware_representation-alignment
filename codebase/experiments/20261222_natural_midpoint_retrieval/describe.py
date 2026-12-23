"""Summarize the ranks already computed on all 3,000 within-class endpoint pairs."""
import csv
import json
from collections import Counter

import numpy as np

from examples import CACHE, OUT, SAMPLES, SPACES
from retrieve import csv_bytes, save


def summarize():
    with (OUT / "same_class.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3000
    assert len({(r['a'],r['c']) for r in rows}) == len(rows)
    assert all(len({SAMPLES[int(r[k])]['label'] for k in 'abc'}) == 1 for r in rows)
    summary = []
    agreement = Counter()
    for space in SPACES:
        population = np.load(CACHE / space / "winners.npy", mmap_mode="r")
        labels = np.asarray([int(r["label"]) for r in SAMPLES])
        same = labels[population["a"]] == labels[population["c"]]
        assert same.sum() == len(rows)
        matched = population[same & (labels[population["b"]] == labels[population["a"]])]
        ranks = np.asarray([int(r[space+"_rank"]) for r in rows])
        assert (ranks == 1).sum() == len(matched)
        first = [r for r in rows if int(r[space+"_rank"]) == 1]
        assert {(r["a"],r["b"],r["c"]) for r in first} == {
            tuple(str(m[k]) for k in 'abc') for m in matched}
        peak = Counter(population["b"][:100].tolist()).most_common(1)[0]
        summary.append(dict(space=space, pairs=len(rows), candidates_per_pair=len(SAMPLES)-2,
            correct_nearest=len(matched), correct_fraction=len(matched)/len(rows),
            classes_with_hit=len(set(labels[matched["a"]])), median_rank=float(np.median(ranks)),
            median_r=float(np.median([float(r[space+"_r"]) for r in rows])),
            peak_id_top100=peak[0], peak_count_top100=peak[1]))
    for row in rows:
        agreement[tuple(space for space in SPACES if int(row[space+"_rank"]) == 1)] += 1
    save(OUT / "within_class_ranks.csv", csv_bytes(summary))
    save(OUT / "within_class_agreement.json", (json.dumps(
        {"+".join(group) or "none": count for group,count in agreement.items()}, indent=2)+"\n").encode())
    for row in summary:
        print(row)
    print(agreement)


if __name__ == "__main__":
    summarize()
