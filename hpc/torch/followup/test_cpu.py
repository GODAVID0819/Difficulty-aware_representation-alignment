"""Offline tests using the real PFT modules with reduced widths and synthetic inputs."""
import copy
import tempfile
from pathlib import Path
import torch
from torch import nn
from omegaconf import OmegaConf
from study import HERE, write_csv
from readout import Ridge, patches, measure, summarize, split_indices
from intervention import ARMS, WEIGHTS, FixedOrder, backward, save, targets
from patch_flow.models.pf_transformer_repa import REPAPatchForcingDiT


def check():
    torch.set_num_threads(2)
    torch.manual_seed(81)
    cfg = OmegaConf.load(HERE/'reference.yaml')
    params = dict(cfg.model.params)
    assert cfg.trainer.params.model.params == cfg.model.params
    params.update(hidden_size=32, num_heads=4, projector_dim=48, z_dim=32)
    model = REPAPatchForcingDiT(**params)
    z, noise = torch.randn(2,4,32,32), torch.randn(2,4,32,32)
    t, y = torch.full((2,256), .5), torch.tensor([0,1])
    teacher, mlp = nn.Linear(16,32), nn.Linear(16,32)
    state = torch.get_rng_state()
    target = targets(teacher, mlp, patches(z), z)
    assert torch.equal(state, torch.get_rng_state())
    assert target['dino'] is target['dino_131'] and target['mlp'] is target['mlp_019']
    inputs = ((z+noise)/2, z-noise, t, y)
    arms = {}
    for name in ARMS:
        net = copy.deepcopy(model)
        opt = torch.optim.AdamW(net.parameters())
        loss, diag = backward(net, inputs, target[name], True, WEIGHTS[name])
        assert torch.isfinite(loss).all()
        assert bool(diag) == (name != 'vanilla')
        assert (net.projector[0].weight.grad is None) == (name == 'vanilla')
        opt.step()
        opt.zero_grad(set_to_none=True)
        _, diag = backward(net, inputs, target[name], True, WEIGHTS[name])
        if diag:
            assert diag['cosine'] is not None
        arms[name] = (net, copy.deepcopy(net), opt)
    fit = [(z, noise, y)]
    test = [(torch.randn_like(z), torch.randn_like(z), y)]
    rows = sum((measure(arms[a][0], a, fit, test, [11,12]) for a in ARMS), [])
    table = summarize(rows, 'vanilla')
    assert len(rows) == 240 and len(table) == 120
    assert all(abs(r['ref_minus_arm']) < 1e-8 for r in table if r['reader']=='noisy')
    r = Ridge()
    r.add(patches(noise), patches(noise))
    r.fit()
    assert (r(patches(z))-patches(z)).square().mean() < 1e-5
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/'training.pt'
        save(p, 1, arms, mlp, [])
        ck = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
        for a, values in arms.items():
            for obj, state in zip(values, ck['arms'][a], strict=True):
                obj.load_state_dict(copy.deepcopy(state))
        del ck, state
        write_csv(Path(d)/'summary.csv', table)
    labels = list(range(1000))*50
    a, b = split_indices(labels, set(range(10000)), False)
    assert len(set(a+b)) == 6000 and min(a+b)>=10000
    dataset = list(range(30))
    assert list(FixedOrder(dataset,1,0,20))[10:] == list(FixedOrder(dataset,1,10,20))
    from information import evaluate, aggregate, SOURCE_ARMS, mask_positions, masked_features
    from study import ratios
    masks = mask_positions(z,22)
    assert (masks.sum(1)==64).all()
    seen = []
    hook = model.register_forward_pre_hook(lambda m,args,kw: seen.append(kw), with_kwargs=True)
    model.eval()
    with torch.no_grad():
        normal = masked_features(model,z,noise,.5,masks)
        other = masked_features(model,z,noise,.5,masks,True)
    hook.remove()
    assert torch.equal(patches(seen[0]['x'])[masks],patches(noise)[masks])
    assert torch.equal(patches(seen[1]['x'])[masks],patches(noise)[masks])
    assert not torch.equal(seen[0]['x'],seen[1]['x'])
    assert (seen[0]['y']==1000).all()
    targets_test = [torch.randn(2,256,32)]
    part = evaluate(model,'vanilla',.5,fit,fit,test,targets_test,targets_test,[11,12])
    summary, comparisons = aggregate({n:part for n in SOURCE_ARMS},[11,12])
    assert len(part)==12 and len(summary)==30 and len(comparisons)==210
    assert all(x['arm_minus_ref']==0 for x in comparisons)
    log = [dict(arm=k,step=20000,mse_grad=1,align_grad=v) for k,v in WEIGHTS.items()]
    assert ratios(log)[-1]['low_pair']==.38
    print('PASS: null labels, six layers, mask isolation, donor swap, paired summary, gradient ratios')
    print('PASS: paired targets, paired RNG, 5 backward passes, probe metrics, state reload, splits and resume order')


if __name__ == '__main__':
    check()
