import argparse, time, os, glob
import numpy as np
import torch
from PIL import Image

import backbones
import glass
from main import net

MEAN, STD = 0.5, 0.1

def load_images(folder, imagesize, limit=None):
    exts = ("*.jpg","*.png","*.jpeg","*.bmp")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(folder, e))
    if limit: files = files[:limit]
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB").resize((imagesize, imagesize))
        x = np.array(im).astype(np.float32)/255.0
        x = (x - MEAN)/STD
        x = np.transpose(x, (2,0,1))
        imgs.append(x)
    arr = np.stack(imgs, 0) if imgs else np.zeros((0,3,imagesize,imagesize), np.float32)
    return torch.from_numpy(arr)

def build_student(device, imagesize, student_dim, dsc_hidden):
    input_shape = (3, imagesize, imagesize)
    _, get_glass = net.callback(
        backbone_names=["resnet18"],
        layers_to_extract_from=["layer2","layer3"],
        pretrain_embed_dimension=student_dim,
        target_embed_dimension=student_dim,
        patchsize=3,
        meta_epochs=1, eval_epochs=1,
        dsc_layers=2, dsc_hidden=dsc_hidden, dsc_margin=0.5,
        train_backbone=False, pre_proj=1, mining=1, noise=0.015,
        radius=0.75, p=0.5, lr=1e-4, svd=0, step=20, limit=392
    )
    return get_glass(input_shape, device)[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--imagesize", type=int, default=288)
    ap.add_argument("--student_dim", type=int, default=512)
    ap.add_argument("--dsc_hidden", type=int, default=512)
    ap.add_argument("--folder", required=True, help="folder with test images")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = build_student(device, args.imagesize, args.student_dim, args.dsc_hidden)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state if isinstance(state, dict) else state["state_dict"], strict=False)
    model.eval().to(device)

    # Load data
    X = load_images(args.folder, args.imagesize)
    n = X.shape[0]
    if n == 0:
        print("No images found.")
        return

    # Warmup
    W = 10
    with torch.no_grad():
        for _ in range(W):
            xx = X[:min(n, args.batch)].to(device)
            _ = model._predict(xx)

    # Measure
    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        i = 0
        while i < n:
            xx = X[i:i+args.batch].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model._predict(xx)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0)
            times.append(dt)
            i += args.batch

    total_imgs = n
    total_time = sum(times)
    avg_per_batch = (total_time / len(times)) * 1000.0
    avg_per_img = (total_time / total_imgs) * 1000.0
    fps = total_imgs / total_time

    print(f"BATCH={args.batch}  images={total_imgs}")
    print(f"Avg latency / batch: {avg_per_batch:.2f} ms")
    print(f"Avg latency / image: {avg_per_img:.2f} ms")
    print(f"Throughput: {fps:.2f} img/s")

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device=device) / (1024**2)
        print(f"Peak CUDA memory: {peak:.1f} MB")

if __name__ == "__main__":
    main()
