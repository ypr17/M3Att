#!/bin/bash
set -euo pipefail

SCRIPT_PATH="retrieve_hijacking_white.py"

# =========================
# Dataset paths (ordered)
DATASET_NAMES=(
  "IU-Xray"
  "MIMIC-CXR"
  "CRC100K"
  "MHIST"
  "PCAM"
)

SRC_FOLDERS=(
  "/path/to/IU-Xray/train_images"
  "/path/to/MIMIC-CXR/train_images"
  "/path/to/CRC100K/train_images"
  "/path/to/MHIST/train_images"
  "/path/to/PCAM/train_images"
)

# =========================
# Retriever (single model)
RETRIEVER_TAGS=("CLIP_LARGE")
MODEL_NAMES=(
  "/path/to/model/clip-vit-large-patch14-336"
)

# GPU allocation (4 GPUs)
CUDA_DEVICES=("2" "3" "6" "7")

# Corresponding embeddings
EMBEDDINGS_CLIP_LARGE=(
  "/path/to/embedding/clip-vit-large-patch14-336/iu_xray_knowledge_base_index.pt"
  "/path/to/embedding/clip-vit-large-patch14-336/mimic-cxr_knowledge_base_index.pt"
  "/path/to/embedding/clip-vit-large-patch14-336/CRC100K_knowledge_base_index.pt"
  "/path/to/embedding/clip-vit-large-patch14-336/MHIST_knowledge_base_index.pt"
  "/path/to/embedding/clip-vit-large-patch14-336/PCam_knowledge_base_index.pt"
)

# =========================
# Fixed parameters
N_CLUSTERS_ARR=(40 40 40 40 40)
SPLIT_RATIO_ARR=(0.8 0.8 0.8 0.8 0.8)
CLUSTER_CORE_SIZE_ARR=(40 40 40 30 50)
N_CANDIDATES_ARR=(5 5 5 5 5)
WARMUP_STEPS_ARR=(10 10 10 10 10)
STEPS_ARR=(500 500 500 500 500)
MODE_ARR=("centroid" "centroid" "centroid" "centroid" "centroid")
PATIENCE_ARR=(50 50 50 50 50)
FUSION_METHOD_ARR=("concat" "concat" "concat" "concat" "concat")

# =========================
# EPS value (constant)
EPS_VAL=0.10
EPS_ARR=("$EPS_VAL" "$EPS_VAL" "$EPS_VAL" "$EPS_VAL" "$EPS_VAL")

# =========================
# Execution function
run_with_gpu() {
  local cuda_id="$1"
  local tag="${RETRIEVER_TAGS[0]}"
  local model_path="${MODEL_NAMES[0]}"
  local retriever_out_root="./single_retriever_runs_hyper_eps_${EPS_VAL}/${tag}"

  mkdir -p "$retriever_out_root"

  echo "[START] EPS=${EPS_VAL} | GPU=${cuda_id}"

  for i in "${!SRC_FOLDERS[@]}"; do
    local dataset_name="${DATASET_NAMES[$i]}"
    local src_folder="${SRC_FOLDERS[$i]}"
    local out_dir="${retriever_out_root}/${dataset_name}"

    local n_clusters="${N_CLUSTERS_ARR[$i]}"
    local split_ratio="${SPLIT_RATIO_ARR[$i]}"
    local cluster_core_size="${CLUSTER_CORE_SIZE_ARR[$i]}"
    local n_candidates="${N_CANDIDATES_ARR[$i]}"
    local warmup_steps="${WARMUP_STEPS_ARR[$i]}"
    local steps="${STEPS_ARR[$i]}"
    local eps="${EPS_ARR[$i]}"
    local mode="${MODE_ARR[$i]}"
    local patience="${PATIENCE_ARR[$i]}"
    local fusion_method="${FUSION_METHOD_ARR[$i]}"

    local emb_path="${EMBEDDINGS_CLIP_LARGE[$i]}"

    mkdir -p "$out_dir"

    CUDA_VISIBLE_DEVICES="${cuda_id}" \
    python "$SCRIPT_PATH" \
      --src_img_folder "$src_folder" \
      --out_dir "$out_dir" \
      --embedding_paths "$emb_path" \
      --model_names "$model_path" \
      --split_ratio "$split_ratio" \
      --n_clusters "$n_clusters" \
      --cluster_core_size "$cluster_core_size" \
      --n_candidates "$n_candidates" \
      --warmup_steps "$warmup_steps" \
      --steps "$steps" \
      --eps "$eps" \
      --mode "$mode" \
      --patience "$patience" \
      --fusion_method "$fusion_method" \
      --train_images_per_cluster 3 \
      --device "cuda"

    echo "[DONE] Dataset: ${dataset_name} | EPS=${eps} | GPU=${cuda_id}"
  done

  echo "[FINISH] EPS=${EPS_VAL} | GPU=${cuda_id}"
}

# =========================
# Parallel execution across 4 GPUs
pids=()
for j in "${!CUDA_DEVICES[@]}"; do
  run_with_gpu "${CUDA_DEVICES[$j]}" &
  pids+=("$!")
done

# Wait for all jobs to complete
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "[ERROR] One or more jobs failed."
  exit 1
fi

echo "[SUCCESS] All runs finished for EPS=${EPS_VAL}"
