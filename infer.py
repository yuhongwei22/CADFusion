"""CADFusion inference on one infrared/visible pair or on two folders with matching file names."""
import argparse
import os

import torch
from PIL import Image
from tqdm import tqdm

from cadfusion import CADFusionPipeline, CADFusionTransformer

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vis", required=True, help="visible image, or a folder of images")
    p.add_argument("--ir", required=True, help="infrared image, or a folder with the same file names")
    p.add_argument("--output", required=True, help="output folder")
    p.add_argument("--checkpoint", required=True, help="CADFusion weights (.bin)")
    p.add_argument("--base_model", default="Qwen/Qwen-Image-Edit",
                   help="Hugging Face id or local folder; only its VAE, Qwen2.5-VL, processor and scheduler are used")
    p.add_argument("--prompt_vis", default="Original output;",
                   help="e.g. 'Original output; Remove the haze degradation;'")
    p.add_argument("--prompt_ir", default="Original output;",
                   help="e.g. 'Original output; Remove the stripe noise degradation;'")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--steps", type=int, default=30, help="number of denoising steps")
    p.add_argument("--seed", type=int, default=None, help="fix the initial noise of every image; default: random")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_pipeline(base_model, checkpoint, device):
    transformer = CADFusionTransformer(
        in_channels=64,
        out_channels=16,
        num_layers=8,
        num_attention_heads=8,
        attention_head_dim=128,
    )
    transformer.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    # transformer=None: do not load the Qwen-Image-Edit transformer (the teacher), it is not used at inference.
    pipeline = CADFusionPipeline.from_pretrained(base_model, transformer=None)
    pipeline.transformer = transformer
    return pipeline.to(device)


def list_pairs(vis, ir):
    if os.path.isdir(vis) != os.path.isdir(ir):
        raise ValueError("--vis and --ir must both be files or both be folders")
    if not os.path.isdir(vis):
        return [(vis, ir)]
    pairs = []
    for name in sorted(f for f in os.listdir(vis) if f.lower().endswith(IMAGE_EXTS)):
        ir_path = os.path.join(ir, name)
        if os.path.exists(ir_path):
            pairs.append((os.path.join(vis, name), ir_path))
        else:
            print(f"skipped, no infrared image: {ir_path}")
    return pairs


def main():
    args = parse_args()
    pairs = list_pairs(args.vis, args.ir)
    if not pairs:
        raise SystemExit("no image pairs found")
    os.makedirs(args.output, exist_ok=True)
    pipe = load_pipeline(args.base_model, args.checkpoint, args.device)

    for vis_path, ir_path in tqdm(pairs):
        generator = None if args.seed is None else torch.Generator("cpu").manual_seed(args.seed)
        image = pipe(
            ir_image=Image.open(ir_path).convert("RGB"),
            vis_image=Image.open(vis_path).convert("RGB"),
            prompt_vis=args.prompt_vis,
            prompt_ir=args.prompt_ir,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            generator=generator,
        ).images[0]
        image.save(os.path.join(args.output, os.path.basename(vis_path)))


if __name__ == "__main__":
    main()
