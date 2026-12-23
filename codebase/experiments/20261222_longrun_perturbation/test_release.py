"""CPU numerical audit. Run with the environment in environment.sh."""
import json
import zipfile
import torch
from weights import check_weights, ROOT, SIT
from official_sit import sit_xl, vae_codec
from adapters import load_weights
import book


@torch.no_grad()
def main():
    check_weights()
    from assets.upstream_sit import SiT_XL_2
    with zipfile.ZipFile(SIT) as z:
        key, = [k for k in z.namelist() if k.endswith('/data.pkl')]
    weights = load_weights(SIT)
    net = sit_xl(weights)
    with torch.device("meta"):
        original = SiT_XL_2(input_size=32, num_classes=1000)
    original.load_state_dict(weights, strict=True, assign=True)
    original.eval().requires_grad_(False)
    g = torch.Generator().manual_seed(905)
    x = torch.randn((1,4,32,32),generator=g)
    noise = torch.randn(x.shape,generator=g)
    t = torch.tensor([0.55])
    y = torch.tensor([1000])
    z = (1-t)*x + t*noise
    ref = original(z, 1-t, y)
    out = net(z, t, y)
    torch.testing.assert_close(out, -ref, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(z - t*out, z + (1-(1-t))*ref)
    torch.testing.assert_close(z - t*(noise-x), x)
    assert torch.isfinite(out).all()
    codec = vae_codec().eval().requires_grad_(False)
    assert codec.scale.eq(0.18215).all() and codec.bias.eq(0).all()
    value = dict(archive_key=key, weights=len(weights), time=float(t.item()),
                 max_error=(out+ref).abs().max().item(),velocity_rms=out.square().mean().sqrt().item(),
                 matched_official_forward=True, native_vae_scale=0.18215)
    print(value,flush=True)
    book.atomic(ROOT/"audit.json",book.encode(value))


if __name__ == "__main__":
    main()

