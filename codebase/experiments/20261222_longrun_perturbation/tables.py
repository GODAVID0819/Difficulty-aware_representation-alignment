"""Read only completed summaries. Keep the image as the independent unit."""
import csv
import json
import math
from statistics import fmean
from ledger import ROOT, config, book


def load_summary():
    data = {}
    c = config()
    models = c["models"]
    path = c["root"] / "results"
    coverage = json.loads((path / "coverage.json").read_text())
    assert coverage["signature"] == c["sig"] and coverage["complete"]
    assert coverage["verified"] == coverage["total"] == len(list(book.tasks(c)))
    with (path / "by_image.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] not in models:
                continue
            assert int(row["seeds"]) == len(c["seeds"])
            key = (row["model"], row["scene"], row["stage"], row["schedule"],
                   float(row["t"]), row["edit"], int(row["image"]))
            assert key not in data
            data[key] = {name: float(value) for name,value in row.items() if
                         name not in ("model","scene","stage","schedule","t","edit","image","seeds")
                         and value != ""}
    for model in models:
        for scene in c["scenes"]:
            for label in c["classes"]:
                for t in c["noise"]:
                    for stage in ("first", "final"):
                        for schedule in ("fixed", "base_snr"):
                            for edit in book.NAMES:
                                r = data[model, scene, stage, schedule, t, edit, label]
                                if edit == "base" and schedule == "base_snr":
                                    assert math.isclose(r["snr"], ((1-t)/t)**2, rel_tol=1e-5)
                    for edit in book.NAMES:
                        assert (model, scene, "direct", "none", 0., edit, label) in data
    return data


def validate_shards():
    """Check individual SNRs and verify paired controls before plotting."""
    c = config()
    for job in book.tasks(c):
        rows = book.read(c, job)
        if not rows:
            raise ValueError(f"Invalid result {job}")
        for stage, schedule in [("direct","none"),("first","fixed"),("first","base_snr"),
                                ("final","fixed"),("final","base_snr")]:
            group = {r["edit"]: r for r in rows if r["stage"] == stage and r["schedule"] == schedule}
            assert len({r["actual_t"] for r in group.values()}) == 1
            if schedule == "base_snr":
                t = job[-1]
                assert math.isclose(group["base"]["snr"], ((1-t)/t)**2, rel_tol=1e-5)
            elif schedule == "fixed":
                assert group["base"]["actual_t"] == job[-1]
            for kind in ["color", "move"]:
                target = group[kind+"_true"]
                for mode in ["random", "permuted", "random_matched", "permuted_matched"]:
                    ctrl = group[kind+"_"+mode]
                    assert math.isclose(ctrl["edit_rms"], target["edit_rms"], rel_tol=2e-5)
                    if mode.endswith("_matched"):
                        assert math.isclose(ctrl["input_rms"], target["input_rms"], rel_tol=2e-5)
    print("Checked all SNRs, paired times, edit norms, and matched input norms.")


def values(data, model, edit="color_true", field="rgb_projection", *, t=.55,
           stage="final", schedule="base_snr", scene="photo"):
    if stage == "direct":
        t, schedule = 0., "none"
    labels = sorted(k[-1] for k in data if k[:-1] == (model,scene,stage,schedule,t,edit))
    if len(labels) != 8:
        raise ValueError(f"Incomplete image set for {model}, {scene}, {stage}, {schedule}, {t}, {edit}")
    return [data[model,scene,stage,schedule,t,edit,label][field] for label in labels]


def pairs(data):
    rows = []
    for scene in ("photo","disk"):
        edits = ["move_true","move_random_matched"]
        if scene=="disk":
            edits.append("color_true")
        for edit in edits:
            fields = ["rgb_projection","rgb_rmse","relative_edit","relative_error"]
            if scene=="disk":
                fields.append("outside_rmse")
                if edit=="move_true":
                    fields.append("red_dx")
            for stage in ("direct","first","final"):
                for schedule in (["none"] if stage=="direct" else ["base_snr","fixed"]):
                    for t in ([0.] if stage=="direct" else [.25,.55,.75]):
                        for field in fields:
                            cond = dict(scene=scene, stage=stage, schedule=schedule, t=t)
                            y,z = [values(data, model, edit, field, **cond)
                                     for model in ["sit_release","rae"]]
                            rows.append(dict(**cond, edit=edit, metric=field,
                                             sit_7m=fmean(y), rae=fmean(z),
                                             rae_minus_sit_7m=fmean(z)-fmean(y),
                                             rae_higher=sum(a>b for a,b in zip(z,y)),
                                             sit_7m_higher=sum(a<b for a,b in zip(z,y)), images=len(y)))
    return rows


if __name__ == "__main__":
    validate_shards()
    book.csv_file(ROOT/"results"/"paired.csv", pairs(load_summary()))
