"""Measure per-block LDS, keeping the original image/trajectory order."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from diffusion_alignment.models import SiT_models

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
WORK = Path(os.environ['REPRO_WORK'])
ASSETS = WORK / 'assets'
RUN = EXPERIMENTS / '20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k'
SHUFFLE = EXPERIMENTS / '20261208_spatial_shuffle_residual/runs/20261208_ab/six'
TRAJECTORIES = EXPERIMENTS / '20261207_spatial_lds_without_repa/main'
BLOCKS = list(range(1, 29))
TRAJECTORY_STATES = {'trajectory': 'ema', 'trajectory_online': 'model'}
NAMES = {
    'Vanilla SiT': 'SiT without REPA',
    'REPA SiT': 'dinov2-vit-b repa',
    'iREPA SiT': 'dinov2-vit-b irepa',
    'LDS-supervised SiT': 'Direct LDS',
}


def load_student(name, state):
    if name in ('Vanilla SiT', 'LDS-supervised SiT'):
        weight = '0' if name == 'Vanilla SiT' else '0.01'
        source = RUN / weight / 'latest.pt'
        checkpoint = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
        if checkpoint['step'] != 1000 or checkpoint['weight'] != float(weight):
            raise ValueError(f'Incorrect fine-tune endpoint in {source}')
    else:
        method = {'REPA SiT': 'repa', 'iREPA SiT': 'irepa'}[name]
        source = ASSETS / f'sit-xl-2-dinov2-vit-b-{method}.pt'
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
        if checkpoint['steps'] != 100000:
            raise ValueError(f'Incorrect released checkpoint in {source}')
    model = SiT_models['SiT-XL/2'](input_size=32, encoder_depth=8, use_cfg=True,
                                  z_dims=[], fused_attn=True, qk_norm=False)
    weights = {k: v for k, v in checkpoint[state].items() if not k.startswith('projectors.')}
    model.load_state_dict(weights, strict=True, assign=True)
    if len(model.blocks) != len(BLOCKS):
        raise ValueError('Unexpected number of SiT blocks')
    return model.eval().cuda()


def save_shard(path, ids, scores, **extra):
    if scores.shape != (len(ids), len(BLOCKS)) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid measurement for {path}')
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, ids=ids, scores=scores, **extra)
    tmp.replace(path)


def load_shard(path, ids, *, state=None):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as shard:
        np.testing.assert_array_equal(shard['ids'], ids)
        scores = shard['scores']
        if state is not None:
            # The archived EMA run predates storage of the full time series.
            saved_state = shard['state'].item() if 'state' in shard else 'ema'
            if saved_state != state:
                raise ValueError(f'Wrong checkpoint state in {path}')
            if state == 'model':
                np.testing.assert_allclose(shard['t'], 1 - np.arange(50)/50)
                full = shard['lds']
                if full.shape != (len(ids), 50, len(BLOCKS)) or not np.isfinite(full).all():
                    raise ValueError(f'Incomplete trajectory in {path}')
                np.testing.assert_array_equal(scores, full[:, -10:].mean(1, dtype=np.float64))
    if scores.shape != (len(ids), len(BLOCKS)) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid saved scores in {path}')
    return scores


def finish(columns, metadata):
    matrix = np.column_stack([columns[name] for name in NAMES.values()])
    if matrix.shape != (28, 4) or not np.isfinite(matrix).all():
        raise ValueError('Incomplete measurement')
    tmp = OUT / 'layer-model-lds.csv.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['block', *NAMES.values()])
        for block, row in zip(BLOCKS, matrix):
            writer.writerow([block, *(f'{value:.8f}' for value in row)])
    tmp.replace(OUT / 'layer-model-lds.csv')
    metadata['block_8'] = dict(zip(NAMES.values(), matrix[7].tolist()))
    tmp = OUT / 'done.json.tmp'
    tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    tmp.replace(OUT / 'done.json')
    print(metadata)


@torch.inference_mode()
def measure_fixed():
    # Replay the original shuffle experiment's seed, batching and metric.
    sys.path.insert(0, str(EXPERIMENTS / '20261207_sit_block8_lds'))
    from train import MICRO_BATCH, near_far, pair_weights

    reference = {name: json.loads((SHUFFLE / f'{name}.json').read_text()) for name in NAMES}
    size = len(reference['Vanilla SiT']['class_ids'])
    rng = torch.Generator().manual_seed(720000)
    ids = torch.randperm(1000, generator=rng)[:size]
    noise = torch.randn((size, 4, 32, 32), generator=rng)
    moments = torch.load(WORK / 'data/val-moments.pt', weights_only=True, map_location='cpu')
    stats = torch.load(ASSETS / 'sdvae-ft-mse-f8d4-latents-stats.pt', weights_only=True, map_location='cpu')
    scale, bias = [stats[key].cuda().view(1,4,1,1) for key in ('latents_scale','latents_bias')]
    latent = ((moments[ids,:4].cuda() - bias) * scale + noise.cuda()) * 0.5
    weights = pair_weights(torch.device('cuda'))
    columns = {}
    for name, column in NAMES.items():
        expected = reference[name]
        np.testing.assert_array_equal(expected['class_ids'], ids.numpy())
        if expected['shuffle_images'] != MICRO_BATCH or size != 128:
            raise ValueError('Batch or sample count differs from the reference')
        folder = OUT / 'shards' / column.replace(' ', '_')
        folder.mkdir(parents=True, exist_ok=True)
        model = None
        rows = []
        for first in range(0, size, MICRO_BATCH):
            part = slice(first, first + MICRO_BATCH)
            path = folder / f'{first:04}.npz'
            labels = ids[part]
            values = load_shard(path, labels.numpy())
            if values is None:
                if model is None:
                    model = load_student(name, 'model')
                x = latent[part]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tokens = model.forward_features(x, x.new_full((len(x),), 0.5),
                                                    labels.cuda(), encoder_depths=BLOCKS, proj=False)
                near, far = torch.stack([near_far(h, weights) for h in tokens], dim=1).unbind(-1)
                values = (near - far).cpu().numpy()
                del tokens
                np.testing.assert_allclose(values[:, 7], expected['per_image']['original'][part],
                                           rtol=0, atol=1e-3)
                save_shard(path, labels.numpy(), values)
            rows.append(values)
        scores = np.concatenate(rows)
        np.testing.assert_allclose(scores[:, 7], expected['per_image']['original'], rtol=0, atol=1e-3)
        columns[column] = scores.mean(axis=0, dtype=np.float64)
        print(name, 'block 8 / reference', columns[column][7], expected['means']['original'])
        del model
    finish(columns, dict(protocol='fixed', samples=size, weights='online', noise=0.5,
                         dtype='bf16', batch=MICRO_BATCH, seed=720000, direct_lambda=0.01,
                         checkpoints={'Vanilla':101000, 'REPA':100000, 'iREPA':100000, 'Direct LDS':101000}))


@torch.inference_mode()
def measure_trajectory(protocol):
    from contextlib import ExitStack
    from metrics.spatial_metrics import metric_lds
    from samplers import euler_sampler

    # Keep separate shards for the two states of the same Direct LDS checkpoint.
    state = TRAJECTORY_STATES[protocol]
    direct_weights = 'online' if state == 'model' else 'ema'
    print(f'Direct LDS: {RUN / "0.01/latest.pt"} [{state}], output: {OUT}')
    # Take the labels, seeds, batch boundaries and time grid from the original run.
    with (TRAJECTORIES / 'layer-model-lds.csv').open(newline='') as stream:
        original = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(row['block']) for row in original], BLOCKS)
    columns = {key: np.array([float(row[key]) for row in original]) for key in tuple(NAMES.values())[:3]}
    folder = OUT / 'shards' / 'Direct_LDS'
    folder.mkdir(parents=True, exist_ok=True)
    source = TRAJECTORIES / 'sit-xl-2-without-repa'
    model = None
    count, rows, baseline = 0, [], []
    for path in sorted(source.glob('*.npz')):
        with np.load(path, allow_pickle=False) as ref:
            ids = np.column_stack([ref[key] for key in ('ids','class_id','seed')])
            times = ref['t']
            steps = len(times)
            np.testing.assert_allclose(times, 1 - np.arange(50)/50)
            np.testing.assert_array_equal(ids[:, 0], np.arange(count, count+16))
            baseline.append(ref['lds'][:, -10:].mean(1, dtype=np.float64))
        target = folder / path.name
        values = load_shard(target, ids, state=state)
        if values is None:
            if model is None:
                model = load_student('LDS-supervised SiT', state)
            labels = torch.from_numpy(ids[:, 1]).cuda()
            noise = torch.stack([torch.randn(4,32,32, generator=torch.Generator().manual_seed(int(seed)))
                                 for seed in ids[:,2]]).cuda()
            recorded = []

            def collect(module, inputs, output):
                # The archived trajectories use FP32 for patch cosine products.
                with torch.autocast('cuda', enabled=False):
                    recorded.append(metric_lds(output.float(), 16, 16))

            with ExitStack() as stack, torch.autocast('cuda', dtype=torch.bfloat16):
                for block in model.blocks:
                    stack.enter_context(block.register_forward_hook(collect))
                result = euler_sampler(model, noise, labels, num_steps=steps, cfg_scale=1.0)
            if not torch.isfinite(result).all():
                raise ValueError(f'Nonfinite output {target}')
            lds = torch.stack(recorded, dim=1).reshape(len(ids), steps, len(BLOCKS)).cpu().numpy()
            if not np.isfinite(lds).all():
                raise ValueError(f'Nonfinite LDS in {target}')
            values = lds[:, -10:].mean(1, dtype=np.float64)
            save_shard(target, ids, values, lds=lds, t=times, state=state)
        count += len(ids)
        rows.append(values)
        if count % 128 == 0 or count == 2000:
            print('Matched samples:', count)
    if count != 2000:
        raise ValueError(f'Expected 2,000 paired samples, found {count}')
    np.testing.assert_allclose(np.concatenate(baseline).mean(0), columns['SiT without REPA'], atol=1e-8)
    columns['Direct LDS'] = np.concatenate(rows).mean(0)
    finish(columns, dict(protocol=protocol, samples=count, weights='mixed' if state == 'model' else 'ema',
                         weights_by_model={'Vanilla':'ema', 'REPA':'ema', 'iREPA':'ema',
                                           'Direct LDS':direct_weights},
                         direct_state=state, sampler='Euler', cfg_scale=1.0,
                         steps=50, last=10, dtype='bf16', batch=16, direct_lambda=0.01,
                         checkpoints={'Vanilla':100000, 'REPA':100000, 'iREPA':100000, 'Direct LDS':101000}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', choices=['fixed', *TRAJECTORY_STATES])
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT = HERE / 'runs' / args.protocol
    OUT.mkdir(parents=True, exist_ok=True)
    if args.protocol == 'fixed':
        measure_fixed()
    else:
        measure_trajectory(args.protocol)
