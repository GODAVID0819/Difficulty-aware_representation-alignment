#!/usr/bin/env bash
# Stage only the weights used in the two-encoder comparison.
set -euo pipefail
assets=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}/assets
mkdir -p "$assets/sd-vae-ft-ema"
fetch() {
    local url=$1 output="$assets/$2"
    [[ -s "$output" ]] && return
    curl --fail --location --silent --show-error --retry 2 "$url" -o "$output.part"
    mv "$output.part" "$output"
}
hf=https://huggingface.co/REPA-E/iREPA-collections/resolve/f2680c5d6a1cd05d335edb44418ca99d3b0d6b0a
for name in sdvae-ft-mse-f8d4.pt sdvae-ft-mse-f8d4-latents-stats.pt mocov3_vitb.pth; do
    fetch "$hf/pretrained_models/$name" "$name"
done
for enc in dinov2-vit-b mocov3-vit-b; do
    for method in repa irepa; do
        name="sit-xl-2-$enc-$method"
        fetch "$hf/exps_irepa_400k/$name/checkpoints/0100000.pt" "$name.pt"
        fetch "$hf/exps_irepa_400k/$name/args.json" "$name.json"
    done
done
fetch https://ommer-lab.com/files/pft/pft-b_step400k_ema.ckpt pft-b.ckpt
fetch https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth dinov2_vitb14_pretrain.pth
for file in config.json diffusion_pytorch_model.safetensors; do
    fetch "https://huggingface.co/stabilityai/sd-vae-ft-ema/resolve/main/$file" "sd-vae-ft-ema/$file"
done
