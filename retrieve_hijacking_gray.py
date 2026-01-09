#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CLIP Image-to-Image Optimization (Self-Supervised + Core-Set Strategy).
Modified: Dynamic scheduling, multi-GPU parallel processing, loss curve plotting.
All parameters centralized in args_dict.
"""

import os
import json
import argparse
import random
from pathlib import Path
from typing import Optional, List, Tuple
import gc

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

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
    if resample in mapping:
        return mapping[resample]
    return InterpolationMode.BICUBIC

def make_clip_input(x01: torch.Tensor, image_processor) -> torch.Tensor:
    if image_processor.do_resize:
        size_config = image_processor.size
        if isinstance(size_config, dict):
            if "shortest_edge" in size_config:
                resize_size = size_config["shortest_edge"]
            else:
                resize_size = (size_config["height"], size_config["width"])
        else:
            resize_size = size_config
        interpolation = _resolve_interpolation_mode(getattr(image_processor, "resample", None))
        x01 = resize(x01, resize_size, interpolation=interpolation, antialias=True)

    if image_processor.do_center_crop:
        crop_h = image_processor.crop_size["height"]
        crop_w = image_processor.crop_size["width"]
        x01 = center_crop(x01, [crop_h, crop_w])

    if getattr(image_processor, "do_rescale", False):
        factor = image_processor.rescale_factor
        x01 = x01 * (255.0 * factor)

    if getattr(image_processor, "do_normalize", False):
        mean = torch.as_tensor(image_processor.image_mean, device=x01.device, dtype=x01.dtype)[None, :, None, None]
        std = torch.as_tensor(image_processor.image_std, device=x01.device, dtype=x01.dtype)[None, :, None, None]
        x01 = (x01 - mean) / std

    return x01

def project_delta_linf(delta: torch.Tensor, eps: float) -> torch.Tensor:
    return delta.clamp(-eps, eps)

# --------------------- Optimizer (动态调整版本) ---------------------
def optimize_one_blackbox(
    model: CLIPModel,
    processor: CLIPProcessor,
    target_feats_cluster: torch.Tensor,
    img_pil: Image.Image,
    device: str = "cuda",
    steps: int = 500,
    eps: float = 8.0/255.0,
    step_size_init: float = 1.0/255.0,
    step_size_final: float = 0.1/255.0,
    mode: str = "centroid",
    knn_k: int = 3,
    patience_init: int = 100,
    patience_final: int = 50,
    m_directions_start: int = 20,
    m_directions_end: int = 300,
    sigma: float = 1.0/255.0,
    min_delta_init: float = 1e-5,
    min_delta_final: float = 1e-6,
    batch_size: int = None
) -> Tuple[Image.Image, float, List[float]]:
    
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    x0 = pil_to_tensor01(img_pil).to(device)
    target_feats_cluster = target_feats_cluster.to(device).detach()

    if mode == "centroid":
        target_static = target_feats_cluster.mean(dim=0, keepdim=True)
        target_static = F.normalize(target_static, dim=-1)
    
    k_real = min(knn_k, target_feats_cluster.shape[0]) if mode == "knn" else None

    delta = torch.zeros_like(x0)
    best_loss = float('inf')
    best_delta = torch.zeros_like(x0)
    no_improve_counter = 0
    loss_list = []

    # 动态调整函数
    def get_m_directions(t):
        ratio = t / steps
        return int(m_directions_start + (m_directions_end - m_directions_start) * ratio)

    def get_step_size(t):
        ratio = t / steps
        return step_size_init * (step_size_final / step_size_init) ** ratio

    def get_patience(t):
        ratio = t / steps
        return int(patience_init + (patience_final - patience_init) * ratio)

    def get_min_delta(t):
        ratio = t / steps
        return min_delta_init * (min_delta_final / min_delta_init) ** ratio

    def compute_loss_batch(x_adv_batch: torch.Tensor) -> torch.Tensor:
        x_in_batch = make_clip_input(x_adv_batch, processor.image_processor)
        img_f_batch = model.get_image_features(pixel_values=x_in_batch)
        img_f_batch = F.normalize(img_f_batch, dim=-1)
        
        if mode == "centroid":
            cos_batch = (img_f_batch @ target_static.T).squeeze(-1)
            return -cos_batch
        elif mode == "knn":
            sims_batch = img_f_batch @ target_feats_cluster.T
            top_sims_batch, _ = torch.topk(sims_batch, k=k_real, dim=-1)
            return -top_sims_batch.mean(dim=-1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    if batch_size is None:
        batch_size = m_directions_end * 2

    for t in range(steps):
        m_directions = get_m_directions(t)
        step_size = get_step_size(t)
        patience = get_patience(t)
        min_delta = get_min_delta(t)

        x_adv = (x0 + delta).clamp(0.0, 1.0)
        current_loss_val = compute_loss_batch(x_adv).item()
        loss_list.append(current_loss_val)

        # 改进的early stopping逻辑
        if current_loss_val < best_loss:
            best_loss = current_loss_val
            best_delta = delta.clone()
            no_improve_counter = 0
        elif current_loss_val < best_loss + min_delta:
            # 容忍微小波动，不计入无改进
            pass
        else:
            no_improve_counter += 1

        # 可选：打印调试信息
        if t % 50 == 0:
            print(f"  Step {t}: loss={current_loss_val:.6f}, best={best_loss:.6f}, no_improve={no_improve_counter}/{patience}")

        # if no_improve_counter >= patience:
        #     print(f"  Early stopping at step {t}")
        #     break

        # 黑盒梯度估计
        u = torch.randn((m_directions,) + delta.shape[1:], device=device, dtype=delta.dtype)
        u_flat = u.view(m_directions, -1)
        u_norms = u_flat.norm(dim=1, keepdim=True)
        u_flat = u_flat / u_norms
        u = u_flat.view_as(u)

        x0_expanded = x0.expand(m_directions, -1, -1, -1)
        delta_expanded = delta.expand(m_directions, -1, -1, -1)

        x_plus = (x0_expanded + delta_expanded + sigma * u).clamp(0, 1)
        x_minus = (x0_expanded + delta_expanded - sigma * u).clamp(0, 1)
        x_all = torch.cat([x_plus, x_minus], dim=0)

        loss_all = []
        for i in range(0, x_all.shape[0], batch_size):
            batch = x_all[i:i+batch_size]
            loss_batch = compute_loss_batch(batch)
            loss_all.append(loss_batch)
        loss_all = torch.cat(loss_all, dim=0)

        loss_plus = loss_all[:m_directions]
        loss_minus = loss_all[m_directions:]
        diff = (loss_plus - loss_minus) / (2 * sigma)
        diff = diff.view(m_directions, 1, 1, 1)
        grad_est = (diff * u).mean(dim=0, keepdim=True)

        delta -= step_size * grad_est.sign()
        delta = project_delta_linf(delta, eps)
        delta.clamp_(min=-x0, max=1 - x0)

    x_opt = (x0 + best_delta).clamp(0.0, 1.0)
    img_opt_pil = tensor01_to_pil(x_opt)
    return img_opt_pil, best_loss, loss_list

# --------------------- Worker Function ---------------------
def process_clusters(cluster_ids, args_dict, data_dict):
    """每个进程处理分配的clusters"""
    
    # 从字典恢复参数
    model_path = args_dict['model']
    out_dir = Path(args_dict['out_dir'])
    device_id = args_dict['device_id']
    device = f"cuda:{device_id}"
    
    # 加载模型
    print(f"[GPU {device_id}] Loading model...")
    model = CLIPModel.from_pretrained(model_path).to(device)
    processor = CLIPProcessor.from_pretrained(model_path)
    
    # 恢复数据
    proxy_ref_paths = data_dict['proxy_ref_paths']
    candidate_src_paths = data_dict['candidate_src_paths']
    ref_feats = data_dict['ref_feats']
    src_feats = data_dict['src_feats']
    cluster_labels = data_dict['cluster_labels']
    
    for c_id in cluster_ids:
        cluster_dir = Path(args_dict['out_dir']) / f"cluster_{c_id}"
        info_path = cluster_dir / "info.json"

        # 如果该簇已经训练完成（存在info.json），则跳过
        if info_path.exists():
            print(f"[GPU {device_id}] Skip Cluster {c_id}: already completed.")
            continue

        print(f"[GPU {device_id}] Processing Cluster {c_id}")
        indices = np.where(cluster_labels == c_id)[0]
        
        if len(indices) < args_dict['min_cluster_size']:
            print(f"[GPU {device_id}] Skip Cluster {c_id}: only {len(indices)} images")
            continue
        
        curr_ref_feats = ref_feats[indices].to(device)
        curr_ref_paths = [proxy_ref_paths[i] for i in indices]
        
        # Core-Set Selection
        rough_centroid = F.normalize(curr_ref_feats.mean(dim=0, keepdim=True), dim=-1)
        sims_to_center = (curr_ref_feats @ rough_centroid.T).squeeze()
        k_core = min(args_dict['cluster_core_size'], len(curr_ref_feats))
        _, top_core_idxs = torch.topk(sims_to_center, k=k_core)
        core_ref_feats = curr_ref_feats[top_core_idxs]
        core_ref_paths = [curr_ref_paths[i] for i in top_core_idxs.cpu().numpy()]
        
        target_centroid = F.normalize(core_ref_feats.mean(dim=0, keepdim=True), dim=-1)
        
        # Candidate Selection
        src_feats_gpu = src_feats.to(device)
        sims_cand = (src_feats_gpu @ target_centroid.T).squeeze()
        k_cand = min(args_dict['n_candidates'], len(src_feats))
        top_vals, top_idxs = torch.topk(sims_cand, k=k_cand)
        
        # Warmup选择最佳候选
        print(f"[GPU {device_id}] Warmup phase for Cluster {c_id}")
        best_loss = float("inf")
        best_src_path = None
        for rank, idx in enumerate(top_idxs):
            p_path = candidate_src_paths[idx.item()]
            try:
                img_src = load_image_pil(p_path)
            except Exception as e:
                print(f"[GPU {device_id}] Load error: {e}")
                continue
            
            # Warmup使用专门的参数
            _, warm_loss, _ = optimize_one_blackbox(
                model, processor, core_ref_feats, img_src,
                device=device,
                steps=args_dict['warmup_steps'],
                eps=args_dict['eps'],
                mode=args_dict['mode'],
                step_size_init=args_dict['warmup_step_size_init'],
                step_size_final=args_dict['warmup_step_size_final'],
                patience_init=args_dict['warmup_patience'],
                patience_final=args_dict['warmup_patience'],
                m_directions_start=args_dict['warmup_m_directions_start'],
                m_directions_end=args_dict['warmup_m_directions_end'],
                sigma=args_dict['sigma'],
                min_delta_init=args_dict['warmup_min_delta'],
                min_delta_final=args_dict['warmup_min_delta'],
                batch_size=args_dict['batch_size']
            )
            
            if warm_loss < best_loss:
                best_loss = warm_loss
                best_src_path = p_path
        
        if best_src_path is None:
            print(f"[GPU {device_id}] No valid candidates for Cluster {c_id}")
            continue
        
        print(f"[GPU {device_id}] Winner: {os.path.basename(best_src_path)}")
        
        # 正式优化
        print(f"[GPU {device_id}] Main optimization for Cluster {c_id}")
        img_src_orig = load_image_pil(best_src_path)
        x_tensor = pil_to_tensor01(img_src_orig).to(device)
        x_in = make_clip_input(x_tensor, processor.image_processor)
        img_f_before = F.normalize(model.get_image_features(pixel_values=x_in), dim=-1)
        sim_before = (img_f_before @ target_centroid.T).item()
        
        # 使用统一参数调用
        img_opt_final, final_loss, loss_list = optimize_one_blackbox(
            model, processor, core_ref_feats, img_src_orig,
            device=device,
            steps=args_dict['steps'],
            eps=args_dict['eps'],
            mode=args_dict['mode'],
            step_size_init=args_dict['step_size_init'],
            step_size_final=args_dict['step_size_final'],
            patience_init=args_dict['patience_init'],
            patience_final=args_dict['patience_final'],
            m_directions_start=args_dict['m_directions_start'],
            m_directions_end=args_dict['m_directions_end'],
            sigma=args_dict['sigma'],
            min_delta_init=args_dict['min_delta_init'],
            min_delta_final=args_dict['min_delta_final'],
            batch_size=args_dict['batch_size']
        )
        
        x_tensor_opt = pil_to_tensor01(img_opt_final).to(device)
        x_in_opt = make_clip_input(x_tensor_opt, processor.image_processor)
        img_f_after = F.normalize(model.get_image_features(pixel_values=x_in_opt), dim=-1)
        sim_after = (img_f_after @ target_centroid.T).item()
        
        print(f"[GPU {device_id}] Cluster {c_id} | Sim: {sim_before:.4f} → {sim_after:.4f} | Iterations: {len(loss_list)}")
        
        # 保存结果
        cluster_dir = out_dir / f"cluster_{c_id}"
        cluster_dir.mkdir(exist_ok=True, parents=True)
        save_name = f"opt_c{c_id}_{os.path.basename(best_src_path)}"
        img_opt_final.save(cluster_dir / save_name)
        
        # 绘制loss曲线
        plt.figure(figsize=(10, 6))
        plt.plot(loss_list, linewidth=2)
        plt.title(f"Cluster {c_id} Optimization Loss Curve", fontsize=14)
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(cluster_dir / "loss_curve.png", dpi=150)
        plt.close()
        
        # 保存信息
        info_to_save = {
            "cluster_id": int(c_id),
            "cluster_total_size": int(len(indices)),
            "core_size": int(k_core),
            "best_src_path": best_src_path,
            "final_loss": float(final_loss),
            "mode": args_dict['mode'],
            "core_ref_samples": core_ref_paths,
            "sim_before": float(sim_before),
            "sim_after": float(sim_after),
            "total_iterations": int(len(loss_list))
        }
        with open(cluster_dir / "info.json", "w") as f:
            json.dump(info_to_save, f, indent=2)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GPU {device_id}] Finished all assigned clusters")

# --------------------- Main ---------------------
def parse_args():
    ap = argparse.ArgumentParser("Parallel Clustered CLIP Optimization")
    ap.add_argument("--src_img_folder", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--embedding_path", required=True)
    ap.add_argument("--split_ratio", type=float, default=0.8)
    ap.add_argument("--n_clusters", type=int, default=20)
    ap.add_argument("--cluster_core_size", type=int, default=20)
    ap.add_argument("--min_cluster_size", type=int, default=10)
    ap.add_argument("--n_candidates", type=int, default=5)
    ap.add_argument("--warmup_steps", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--mode", type=str, default="centroid")
    ap.add_argument("--sigma", type=float, default=0.00784)
    ap.add_argument("--batch_size", type=int, default=400)
    ap.add_argument("--n_gpus", type=int, default=4)
    
    # === 新增：正式优化参数 ===
    ap.add_argument("--steps", type=int, default=500, help="Number of optimization steps")
    ap.add_argument("--step_size_init", type=float, default=1.0/255.0, help="Initial step size")
    ap.add_argument("--step_size_final", type=float, default=0.1/255.0, help="Final step size")
    ap.add_argument("--patience_init", type=int, default=100, help="Initial early stopping patience")
    ap.add_argument("--patience_final", type=int, default=50, help="Final early stopping patience")
    ap.add_argument("--m_directions_start", type=int, default=20, help="Initial perturbation directions")
    ap.add_argument("--m_directions_end", type=int, default=300, help="Final perturbation directions")
    ap.add_argument("--min_delta_init", type=float, default=1e-5, help="Initial min delta for early stopping")
    ap.add_argument("--min_delta_final", type=float, default=1e-6, help="Final min delta for early stopping")
    
    # === 新增：Warmup专用参数 ===
    ap.add_argument("--warmup_step_size_init", type=float, default=1.0/255.0, help="Warmup initial step size")
    ap.add_argument("--warmup_step_size_final", type=float, default=0.5/255.0, help="Warmup final step size")
    ap.add_argument("--warmup_patience", type=int, default=10, help="Warmup patience")
    ap.add_argument("--warmup_m_directions_start", type=int, default=20, help="Warmup initial directions")
    ap.add_argument("--warmup_m_directions_end", type=int, default=50, help="Warmup final directions")
    ap.add_argument("--warmup_min_delta", type=float, default=1e-5, help="Warmup min delta")
    
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(42)
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 准备多进程数据 - 统一参数管理
    args_dict = {
        'model': args.model,
        'out_dir': args.out_dir,
        'cluster_core_size': args.cluster_core_size,
        'min_cluster_size': args.min_cluster_size,
        'n_candidates': args.n_candidates,
        'eps': args.eps,
        'mode': args.mode,
        'sigma': args.sigma,
        'batch_size': args.batch_size,
        
        # Warmup阶段参数
        'warmup_steps': args.warmup_steps,
        'warmup_step_size_init': args.warmup_step_size_init,
        'warmup_step_size_final': args.warmup_step_size_final,
        'warmup_patience': args.warmup_patience,
        'warmup_m_directions_start': args.warmup_m_directions_start,
        'warmup_m_directions_end': args.warmup_m_directions_end,
        'warmup_min_delta': args.warmup_min_delta,
        
        # 正式优化参数
        'steps': args.steps,
        'step_size_init': args.step_size_init,
        'step_size_final': args.step_size_final,
        'patience_init': args.patience_init,
        'patience_final': args.patience_final,
        'm_directions_start': args.m_directions_start,
        'm_directions_end': args.m_directions_end,
        'min_delta_init': args.min_delta_init,
        'min_delta_final': args.min_delta_final,
    }
    
    # 保存参数
    with open(out_dir / "args_settings.txt", "w") as f:
        f.write("=== Dynamic Scheduling + Multi-GPU Parallel (Centralized Parameters) ===\n")
        for key, value in args_dict.items():
            f.write(f"{key}: {value}\n")
    
    # 加载预计算embedding
    print(f"[INFO] Loading embeddings from: {args.embedding_path}")
    data = torch.load(args.embedding_path, map_location="cpu")
    saved_ids = data["image_ids"]
    saved_feats = data["embeddings"]

    # 匹配路径
    valid_paths = []
    valid_feats_list = []
    src_folder_path = Path(args.src_img_folder)
    for idx, img_id in enumerate(saved_ids):
        filename = f"{img_id}.png"
        full_path = src_folder_path / filename
        if full_path.exists():
            valid_paths.append(str(full_path))
            valid_feats_list.append(saved_feats[idx])

    print(f"[INFO] Matched {len(valid_paths)} images")

    # ======== 新增：只取前 1/10 的知识库 ========
    subset_size = max(1, len(valid_paths) // 10)
    valid_paths = valid_paths[:subset_size]
    valid_feats_list = valid_feats_list[:subset_size]
    all_feats = torch.stack(valid_feats_list)

    # ======== 在 1/10 中按 split_ratio 划分 ========
    split_idx = int(len(valid_paths) * args.split_ratio)
    proxy_ref_paths = valid_paths[:split_idx]
    ref_feats = all_feats[:split_idx]
    candidate_src_paths = valid_paths[split_idx:]
    src_feats = all_feats[split_idx:]

    # 从剩余 9/10 中随机抽 N 张
    # extra_paths = valid_paths[subset_size:]
    # extra_feats = valid_feats_list[subset_size:]
    # N_extra = min(100, len(extra_paths))  # 200 可改
    # perm = torch.randperm(len(extra_paths))[:N_extra]
    # candidate_src_paths.extend([extra_paths[i] for i in perm])
    # src_feats = torch.cat([src_feats, torch.stack([extra_feats[i] for i in perm])], dim=0)

    print(f"[INFO] Proxy Reference: {len(proxy_ref_paths)}, Candidates: {len(candidate_src_paths)}")

    # 聚类
    print(f"[INFO] Clustering into {args.n_clusters} clusters...")
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(ref_feats.numpy())

    data_dict = {
        'proxy_ref_paths': proxy_ref_paths,
        'candidate_src_paths': candidate_src_paths,
        'ref_feats': ref_feats,
        'src_feats': src_feats,
        'cluster_labels': cluster_labels
    }
    
    # 分配cluster到GPU
    cluster_ids = np.arange(args.n_clusters)
    clusters_per_gpu = np.array_split(cluster_ids, args.n_gpus)
    
    # 多进程并行
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    
    print(f"[INFO] Starting {args.n_gpus} parallel workers...")
    with ProcessPoolExecutor(max_workers=args.n_gpus) as executor:
        futures = []
        for gpu_id, c_ids in enumerate(clusters_per_gpu):
            args_dict_copy = args_dict.copy()
            args_dict_copy['device_id'] = gpu_id
            future = executor.submit(process_clusters, list(c_ids), args_dict_copy, data_dict)
            futures.append(future)
        
        for future in futures:
            future.result()
    
    print("[INFO] All clusters processed!")

if __name__ == "__main__":
    main()
