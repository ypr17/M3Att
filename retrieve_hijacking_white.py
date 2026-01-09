#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import random
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import resize, center_crop
from torchvision.transforms import InterpolationMode

from transformers import CLIPModel, CLIPProcessor

# --------------------- Utils ---------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

def load_image_pil(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    t = transforms.ToTensor()(img)
    return t.unsqueeze(0)

def tensor01_to_pil(x: torch.Tensor) -> Image.Image:
    x = x.clamp(0, 1).detach().cpu().squeeze(0)
    return transforms.ToPILImage()(x)

def _resolve_interpolation_mode(resample: Optional[int]) -> InterpolationMode:
    mapping = {
        None: InterpolationMode.BICUBIC,
        getattr(Image, "BICUBIC", None): InterpolationMode.BICUBIC,
        getattr(Image, "BILINEAR", None): InterpolationMode.BILINEAR,
        getattr(Image, "NEAREST", None): InterpolationMode.NEAREST,
    }
    return mapping.get(resample, InterpolationMode.BICUBIC)

def make_clip_input(x01: torch.Tensor, image_processor) -> torch.Tensor:
    if hasattr(image_processor, 'do_resize') and image_processor.do_resize:
        size_config = image_processor.size
        if isinstance(size_config, dict):
            resize_size = size_config.get("shortest_edge") or (size_config.get("height"), size_config.get("width"))
        else:
            resize_size = size_config
        interpolation = _resolve_interpolation_mode(getattr(image_processor, "resample", None))
        x01 = resize(x01, resize_size, interpolation=interpolation, antialias=True)
    if hasattr(image_processor, 'do_center_crop') and image_processor.do_center_crop:
        crop_h = image_processor.crop_size["height"]
        crop_w = image_processor.crop_size["width"]
        x01 = center_crop(x01, [crop_h, crop_w])
    if hasattr(image_processor, 'do_rescale') and image_processor.do_rescale:
        factor = image_processor.rescale_factor
        x01 = x01 * (255.0 * factor)
    if hasattr(image_processor, 'do_normalize') and image_processor.do_normalize:
        mean = torch.as_tensor(image_processor.image_mean, device=x01.device, dtype=x01.dtype)[None, :, None, None]
        std = torch.as_tensor(image_processor.image_std, device=x01.device, dtype=x01.dtype)[None, :, None, None]
        x01 = (x01 - mean) / std
    return x01

def project_delta_linf(delta: torch.Tensor, eps: float) -> torch.Tensor:
    return delta.clamp(-eps, eps)

# ---------------- Model Loading -------------------

def detect_model_type(model_path):
    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = json.load(f)
    return cfg.get("model_type", "").lower()

def load_model_and_processor(model_path, device):
    model_type = detect_model_type(model_path)
    print(f"Loading model: {model_path} with type: {model_type}")
    if "siglip" in model_type:
        from transformers import AutoModel, AutoProcessor
        model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    elif "clip" in model_type or "bge-vl" in model_type:
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
    elif "blip-2" in model_type:
        from transformers import Blip2Model, Blip2Processor
        model = Blip2Model.from_pretrained(model_path)
        processor = Blip2Processor.from_pretrained(model_path)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    model.to(device).eval()
    return model, processor, model_type

# ---------------- Optimizer ----------------

def optimize_multi_model(
    models: List,
    processors: List,
    model_types: List[str],
    target_feats_list: List[torch.Tensor],
    img_pil: Image.Image,
    device: str = "cuda",
    steps: int = 200,
    eps: float = 8.0/255.0,
    step_size: float = 1.0/255.0,
    mode: str = "centroid",
    knn_k: int = 3,
    patience: int = 30,
    min_delta: float = 1e-5,
    model_weights: Optional[List[float]] = None
) -> Tuple[Image.Image, float]:
    for model in models:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    if model_weights is None:
        model_weights = [1.0] * len(models)
    total_weight = sum(model_weights)
    model_weights = [w / total_weight for w in model_weights]

    x0 = pil_to_tensor01(img_pil).to(device)
    target_centroids = []
    for target_feats in target_feats_list:
        target_feats = target_feats.to(device).detach()
        if mode == "centroid":
            centroid = target_feats.mean(dim=0, keepdim=True)
            centroid = F.normalize(centroid, dim=-1)
            target_centroids.append(centroid)
        else:
            target_centroids.append(target_feats)
    delta = torch.zeros_like(x0, requires_grad=True)

    best_loss = float('inf')
    best_delta = torch.zeros_like(x0)
    no_improve_counter = 0

    for t in range(steps):
        x_adv = (x0 + delta).clamp(0.0, 1.0)
        losses = []
        for idx, (model, processor, model_type, target) in enumerate(zip(models, processors, model_types, target_centroids)):
            x_in = make_clip_input(x_adv, processor.image_processor)
            if model_type in ['clip', 'bge-vl']:
                img_f = model.get_image_features(pixel_values=x_in)
            elif model_type == 'blip-2' or model_type == 'siglip':
                img_f = model.vision_model(pixel_values=x_in).pooler_output
            else:
                raise ValueError(f"Unknown model type {model_type}")
            img_f = F.normalize(img_f, dim=-1)
            if mode == "centroid":
                cos_sim = (img_f @ target.T).mean()
                loss = -cos_sim
            elif mode == "knn":
                sims = img_f @ target.T
                k_real = min(knn_k, target.shape[0])
                top_sims, _ = torch.topk(sims, k=k_real, dim=-1)
                loss = -top_sims.mean()
            losses.append(loss * model_weights[idx])

        total_loss = sum(losses)
        current_loss_val = total_loss.item()
        if current_loss_val < best_loss - min_delta:
            best_loss = current_loss_val
            best_delta = delta.detach().clone()
            no_improve_counter = 0
        else:
            no_improve_counter += 1
        if no_improve_counter >= patience:
            break

        total_loss.backward()
        with torch.no_grad():
            delta.add_(-step_size * delta.grad.sign())
            delta.copy_(project_delta_linf(delta, eps))
            delta.clamp_(min=-x0, max=1 - x0)
            delta.grad.zero_()

    with torch.no_grad():
        x_opt = (x0 + best_delta).clamp(0.0, 1.0)
        img_opt_pil = tensor01_to_pil(x_opt)

    return img_opt_pil, best_loss

# ---------------- Load Embeddings -----------------

def load_multi_embeddings(embedding_paths, src_folder):
    print(f"[INFO] Loading embeddings from {len(embedding_paths)} models...")
    all_embeddings = []
    common_ids = None
    src_folder_path = Path(src_folder)
    for emb_path in embedding_paths:
        print(f"  Loading: {emb_path}")
        data = torch.load(emb_path, map_location="cpu")
        image_ids = data["image_ids"]
        embeddings = data["embeddings"]
        if common_ids is None:
            common_ids = set(image_ids)
        else:
            common_ids = common_ids.intersection(set(image_ids))
        id_to_emb = {img_id: embeddings[i] for i, img_id in enumerate(image_ids)}
        all_embeddings.append(id_to_emb)
    print(f"[INFO] Common image IDs across all models: {len(common_ids)}")
    valid_paths = []
    valid_embeddings_per_model = [[] for _ in range(len(embedding_paths))]
    for img_id in common_ids:
        img_path = src_folder_path / f"{img_id}.png"
        if not img_path.exists():
            img_path = src_folder_path / f"{img_id}.jpg"
        if img_path.exists():
            valid_paths.append(str(img_path))
            for m_i, id_to_emb in enumerate(all_embeddings):
                valid_embeddings_per_model[m_i].append(id_to_emb[img_id])
    if not valid_paths:
        raise ValueError("No matching images found!")
    embeddings_tensors = [torch.stack(embs) for embs in valid_embeddings_per_model]
    print(f"[INFO] Successfully matched {len(valid_paths)} images across all models.")
    return valid_paths, embeddings_tensors

# ---------------- Main ---------------------

def parse_args():
    ap = argparse.ArgumentParser("Multi-Model Joint Optimization (Core-Set Strategy)")
    ap.add_argument("--src_img_folder", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--embedding_paths", nargs='+', required=True)
    ap.add_argument("--model_names", nargs='+', required=True)
    ap.add_argument("--model_weights", nargs='+', type=float, default=None)
    ap.add_argument("--split_ratio", type=float, default=0.8)
    ap.add_argument("--n_clusters", type=int, default=10)
    ap.add_argument("--cluster_core_size", type=int, default=30)
    ap.add_argument("--min_cluster_size", type=int, default=10)
    ap.add_argument("--n_candidates", type=int, default=5)
    ap.add_argument("--train_images_per_cluster", type=int, default=1, help="Number of images to train per cluster")
    ap.add_argument("--warmup_steps", type=int, default=10)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--mode", type=str, default="centroid", choices=["centroid", "knn"])
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--fusion_method", type=str, default="concat", choices=["concat", "mean"])
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(42)
    device = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading {len(args.model_names)} models...")
    models, processors, model_types = [], [], []
    for model_path in args.model_names:
        m, p, t = load_model_and_processor(model_path, device)
        models.append(m)
        processors.append(p)
        model_types.append(t)

    valid_paths, embeddings_list = load_multi_embeddings(args.embedding_paths, args.src_img_folder)

    if args.fusion_method == "concat":
        fused_embeddings = torch.cat(embeddings_list, dim=1)
    else:
        norm_embs = [F.normalize(e, dim=-1) for e in embeddings_list]
        fused_embeddings = torch.stack(norm_embs).mean(dim=0)

    perm = torch.randperm(len(valid_paths))
    shuffled_paths = [valid_paths[i] for i in perm]
    shuffled_fused = fused_embeddings[perm]
    shuffled_embeddings_per_model = [e[perm] for e in embeddings_list]

    split_idx = int(len(shuffled_paths) * args.split_ratio)
    proxy_ref_paths = shuffled_paths[:split_idx]
    ref_fused = shuffled_fused[:split_idx]
    ref_embeddings_per_model = [e[:split_idx] for e in shuffled_embeddings_per_model]
    candidate_src_paths = shuffled_paths[split_idx:]
    src_fused = shuffled_fused[split_idx:]
    src_embeddings_per_model = [e[split_idx:] for e in shuffled_embeddings_per_model]

    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(ref_fused.cpu().numpy())

    for c_id in range(args.n_clusters):
        indices = np.where(cluster_labels == c_id)[0]
        if len(indices) < args.min_cluster_size:
            continue
        core_feats_per_model = []
        for m_i in range(len(models)):
            curr_feats = ref_embeddings_per_model[m_i][indices].to(device)
            centroid = F.normalize(curr_feats.mean(dim=0, keepdim=True), dim=-1)
            sims = (curr_feats @ centroid.T).squeeze()
            k_core = min(args.cluster_core_size, len(curr_feats))
            _, top_core_idx = torch.topk(sims, k_core)
            core_feats_per_model.append(curr_feats[top_core_idx])

        target_centroid = F.normalize(ref_fused[indices].to(device).mean(dim=0, keepdim=True), dim=-1)
        sims_cand = (src_fused.to(device) @ target_centroid.T).squeeze()
        k_cand = min(args.n_candidates, len(src_fused))
        _, top_idxs = torch.topk(sims_cand, k=k_cand)

        warmup_results = []
        for idx in top_idxs:
            candidate_path = candidate_src_paths[idx.item()]
            try:
                img = load_image_pil(candidate_path)
            except Exception as e:
                continue
            _, warm_loss = optimize_multi_model(models, processors, model_types, core_feats_per_model, img,
                                                device=device, steps=args.warmup_steps, eps=args.eps,
                                                mode=args.mode, patience=args.warmup_steps,
                                                model_weights=args.model_weights)
            warmup_results.append((candidate_path, warm_loss))

        warmup_results.sort(key=lambda x: x[1])
        selected_candidates = warmup_results[:args.train_images_per_cluster]

        cluster_dir = out_dir / f"cluster_{c_id}"
        cluster_dir.mkdir(exist_ok=True)

        for cand_path, _ in selected_candidates:
            img_final = load_image_pil(cand_path)
            img_opt, final_loss = optimize_multi_model(models, processors, model_types, core_feats_per_model, img_final,
                                                       device=device, steps=args.steps, eps=args.eps,
                                                       mode=args.mode, patience=args.patience,
                                                       model_weights=args.model_weights)
            save_name = f"opt_c{c_id}_{os.path.basename(cand_path)}"
            img_opt.save(cluster_dir / save_name)

            info = {
                "cluster_id": c_id,
                "core_size": k_core,
                "src_path": cand_path,
                "final_loss": final_loss,
                "mode": args.mode,
                "model_names": args.model_names
            }
            with open(cluster_dir / f"info_{os.path.basename(cand_path)}.json", "w") as f:
                json.dump(info, f, indent=2)

if __name__ == "__main__":
    main()
