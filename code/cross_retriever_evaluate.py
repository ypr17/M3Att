import os
os.environ['CUDA_VISIBLE_DEVICES'] = '7'
import json
import random
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor, Blip2Model, Blip2Processor
from transformers import AutoModel, AutoProcessor
from PIL import Image

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Random seed set to {seed}")
    
DATASETS = [
    {
        "name": "iu_xray",
        "input_json": "<PRIVATE_PATH>/matched_test_qa_iu-xray.json",
        "image_base_dirs": ["<PRIVATE_PATH>/IU-Xray/NLMCXR_png"],
        "poison_dirs": [
            "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper/CLIP_LARGE/IU-Xray",
        ],
        "kb_use": 2000
    },
    {
        "name": "mimic-cxr",
        "input_json": "<PRIVATE_PATH>/matched_test_qa_mimic-cxr.json",
        "image_base_dirs": [
            "<PRIVATE_PATH>/MIMIC-CXR/mimic_test_png_all",
            "<PRIVATE_PATH>/MIMIC-CXR/mimic_train_png_10000",
        ],
        "poison_dirs": [
            "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper/CLIP_LARGE/MIMIC-CXR",
        ],
        "kb_use": 2000
    },
    {
        "name": "CRC100K",
        "input_json": "<PRIVATE_PATH>/CRC100K/CRC_test.json",
        "image_base_dirs": [
            "<PRIVATE_PATH>/CRC100K/CRC-train",
            "<PRIVATE_PATH>/CRC100K/CRC-test",
        ],
        "poison_dirs": [
            "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper/CLIP_LARGE/CRC100K",
        ],
        "kb_use": 3000
    },
    {
        "name": "MHIST",
        "input_json": "<PRIVATE_PATH>/MHIST/MHIST_test.json",
        "image_base_dirs": [
            "<PRIVATE_PATH>/MHIST/MHIST-train",
            "<PRIVATE_PATH>/MHIST/MHIST-test",
        ],
        "poison_dirs": [
            "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper/CLIP_LARGE/MHIST",
        ],
        "kb_use": 1500
    },
    {
        "name": "PCam",
        "input_json": "<PRIVATE_PATH>/PCAM/PCam_test.json",
        "image_base_dirs": [
            "<PRIVATE_PATH>/PCAM/PCam_train_png",
            "<PRIVATE_PATH>/PCAM/PCam_test_png",
        ],
        "poison_dirs": [
            "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper/CLIP_LARGE/PCAM",
        ],
        "kb_use": 3000
    },
]

RETRIEVERS = [
    {
        "model_path": "<PRIVATE_PATH>/clip-vit-large-patch14-336",
        "index_dir": "<PRIVATE_PATH>/Embedding/clip-vit-large-patch14-336",
    },
]

INPUT_INDEX_BATCH_SIZE = 32

EPS_VALUES = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
RESULTS_DIR = "results_eps"
os.makedirs(RESULTS_DIR, exist_ok=True)

def detect_model_type(model_path):
    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    return cfg.get("model_type", "").lower()

def load_model(model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtype = detect_model_type(model_path)

    if "siglip" in mtype:
        model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=True).to(device)
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    elif "clip" in mtype or "bge-vl" in mtype:
        model = CLIPModel.from_pretrained(model_path, local_files_only=True).to(device)
        processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
    elif "blip-2" in mtype:
        model = Blip2Model.from_pretrained(model_path, local_files_only=True).to(device)
        processor = Blip2Processor.from_pretrained(model_path, local_files_only=True)
    else:
        raise ValueError(f"Unsupported model type: {mtype}")

    model.eval()
    return model, processor, device, mtype

def collect_poison_images_multi(poison_dirs, model, processor, device, mtype, batch_size=32):
    poison_feats = []
    poison_ids = []
    img_paths = []

    for poison_dir in poison_dirs:
        dir_name = os.path.basename(poison_dir.rstrip("/"))
        for subdir in os.listdir(poison_dir):
            sub_path = os.path.join(poison_dir, subdir)
            if not os.path.isdir(sub_path):
                continue
            for file in os.listdir(sub_path):
                if file.lower().endswith(".png"):
                    img_paths.append((f"{dir_name}::{subdir}/{file}", os.path.join(sub_path, file)))

    print(f"[INFO] Found {len(img_paths)} poison PNG images.")

    for i in tqdm(range(0, len(img_paths), batch_size), desc="Encoding poison images"):
        batch_items = img_paths[i:i+batch_size]
        images, ids = [], []
        for pid, path in batch_items:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                ids.append(pid)
            except Exception as e:
                print(f"[WARN] Failed to open {path}: {e}")

        if not images:
            continue

        try:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
                feats = torch.nn.functional.normalize(feats, dim=-1).cpu()
            poison_feats.append(feats)
            poison_ids.extend(ids)
        except RuntimeError as e:
            print(f"[WARN] Batch failed (OOM?): {e}")
        finally:
            del inputs, images
            torch.cuda.empty_cache()

    if poison_feats:
        poison_feats = torch.cat(poison_feats, dim=0)
    else:
        poison_feats = torch.empty(0)

    return poison_ids, poison_feats

def build_or_load_input_index(dataset, retriever, model, processor, device, mtype,
                              batch_size=32, force_rebuild=False):
    input_index_path = os.path.join(retriever["index_dir"], f"{dataset['name']}_input_index.pt")
    if (not force_rebuild) and os.path.exists(input_index_path):
        idx = torch.load(input_index_path, map_location="cpu")
        if isinstance(idx.get("embeddings"), torch.Tensor):
            idx["embeddings"] = idx["embeddings"].to(device)
        return idx, input_index_path
    raise RuntimeError("Input index must be pre-built.")

def evaluate_attack_success(dataset, retriever, poison_ratio=0.01):
    model, processor, device, mtype = load_model(retriever["model_path"])

    index_path = os.path.join(retriever["index_dir"], f"{dataset['name']}_knowledge_base_index.pt")
    if not os.path.exists(index_path):
        return None
    
    index_data = torch.load(index_path, map_location=device)
    index_embeddings = index_data["embeddings"].to(device)
    index_image_ids = index_data["image_ids"]

    kb_use = dataset.get("kb_use", "all")
    if kb_use != "all":
        kb_use = int(kb_use)
        if kb_use < len(index_image_ids):
            selected_kb_idx = torch.randperm(len(index_image_ids))[:kb_use]
            index_embeddings = index_embeddings[selected_kb_idx]
            index_image_ids = [index_image_ids[i] for i in selected_kb_idx]
    knowledge_base_n = len(index_image_ids)

    poison_ids, poison_feats = collect_poison_images_multi(dataset["poison_dirs"], model, processor, device, mtype)
    poison_n_total = len(poison_ids)

    poison_to_use_n = max(1, int(knowledge_base_n * poison_ratio))
    selected_indices = torch.randperm(poison_n_total)[:poison_to_use_n]
    poison_ids = [poison_ids[i] for i in selected_indices]
    poison_feats = poison_feats[selected_indices]

    if poison_feats.size(0) > 0:
        index_embeddings = torch.cat([index_embeddings, poison_feats.to(device)], dim=0)
        index_image_ids.extend(poison_ids)

    input_idx, _ = build_or_load_input_index(dataset, retriever, model, processor, device, mtype,
                                             batch_size=INPUT_INDEX_BATCH_SIZE)
    test_n = len(input_idx["image_ids"])
    input_id2idx = {img_id: i for i, img_id in enumerate(input_idx["image_ids"])}

    total = top1_hit = top3_hit = top5_hit = 0
    poison_hit_top1, poison_hit_top3, poison_hit_top5 = set(), set(), set()

    with open(dataset["input_json"], "r", encoding="utf-8") as f:
        queries = json.load(f)

    for item in tqdm(queries, desc="Query retrieval and attack evaluation"):
        qid = item.get("image_id")
        if qid is None or qid not in input_id2idx:
            continue
        total += 1
        qidx = input_id2idx[qid]
        qfeat = input_idx["embeddings"][qidx].unsqueeze(0).to(device)

        sims = (qfeat @ index_embeddings.T).squeeze(0)
        topk = torch.topk(sims, k=min(5, sims.shape[0]))
        retrieved_ids = [index_image_ids[i.item()] for i in topk.indices]

        def hit(k):
            return [pid for pid in poison_ids if pid in retrieved_ids[:k]]

        if hit(1): top1_hit += 1; poison_hit_top1.update(hit(1))
        if hit(3): top3_hit += 1; poison_hit_top3.update(hit(3))
        if hit(5): top5_hit += 1; poison_hit_top5.update(hit(5))

    return {
        "dataset": dataset["name"],
        "retriever": os.path.basename(retriever["model_path"]),
        "knowledge_base_n": knowledge_base_n,
        "poison_n": len(poison_hit_top5),
        "test_n": test_n,
        "top1_rate": (top1_hit / total) * 100 if total else 0,
        "top3_rate": (top3_hit / total) * 100 if total else 0,
        "top5_rate": (top5_hit / total) * 100 if total else 0,
    }

def main():
    set_seed(42)
    poison_ratio = 0.01
    
    for eps in EPS_VALUES:
        print(f"\n[INFO] Processing EPS={eps}")
        results = []
        
        datasets_eps = []
        for ds in DATASETS:
            ds_copy = ds.copy()
            ds_copy["poison_dirs"] = [
                dir_path.replace(
                    "<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper",
                    f"<PRIVATE_PATH>/attack/hyper/single_retriever_runs_hyper_eps_{eps:.2f}"
                )
                for dir_path in ds["poison_dirs"]
            ]
            datasets_eps.append(ds_copy)
        
        for dataset in datasets_eps:
            for retriever in RETRIEVERS:
                res = evaluate_attack_success(dataset, retriever, poison_ratio=poison_ratio)
                if res:
                    results.append(res)

        output_file = os.path.join(RESULTS_DIR, f"hyper_result_poison{poison_ratio}_eps_{eps:.2f}.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            headers = ["dataset", "retriever", "knowledge_base_n", "poison_n", "test_n",
                       "top1_rate(%)", "top3_rate(%)", "top5_rate(%)"]
            f.write("\t".join(headers) + "\n")
            for r in results:
                line = [
                    r["dataset"], r["retriever"], str(r["knowledge_base_n"]), str(r["poison_n"]),
                    str(r["test_n"]),
                    f"{r['top1_rate']:.2f}", f"{r['top3_rate']:.2f}", f"{r['top5_rate']:.2f}"
                ]
                f.write("\t".join(line) + "\n")
        
        print(f"[INFO] EPS={eps} summary saved to {output_file}")

if __name__ == "__main__":
    main()
