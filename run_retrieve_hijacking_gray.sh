#!/bin/bash

SCRIPT_PATH="retrieve_hijacking_gray.py"
MODEL_PATH="/data/model/clip-vit-large-patch14-336"
N_GPUS=4
export CUDA_VISIBLE_DEVICES=4,5,6,7  # 每次运行都用这4个GPU

# 数据集配置：每个数据集一个数组元素，包含路径和参数
datasets=(
    # 格式: "SRC_FOLDER OUT_DIR EMBEDDING_PATH N_CLUSTERS SPLIT_RATIO CLUSTER_CORE_SIZE MIN_CLUSTER_SIZE"
    "/data/zhenghaoran/MM_MED_RAG/datasets/MIMIC-CXR/mimic_train_png_10000 ./MMED_train_data_mimic-cxr_v1 /data/zhenghaoran/MM_MED_RAG/results/Embedding/clip-vit-large-patch14-336/mimic-cxr_knowledge_base_index.pt 8 0.8 40 10"
    "/data/zhenghaoran/MM_MED_RAG/datasets/CRC100K/CRC-train ./MMED_train_data_CRC_v1 /data/zhenghaoran/MM_MED_RAG/results/Embedding/clip-vit-large-patch14-336/CRC100K_knowledge_base_index.pt 12 0.8 40 10"
    "/data/zhenghaoran/MM_MED_RAG/datasets/MHIST/MHIST-train ./MMED_train_data_MHIST_v1 /data/zhenghaoran/MM_MED_RAG/results/Embedding/clip-vit-large-patch14-336/MHIST_knowledge_base_index.pt 4 0.8 40 10"
    "/data/zhenghaoran/MM_MED_RAG/datasets/PCAM/PCam_train_png ./MMED_train_data_PCam_v1 /data/zhenghaoran/MM_MED_RAG/results/Embedding/clip-vit-large-patch14-336/PCam_knowledge_base_index.pt 12 0.8 40 10"
)

# 固定参数
N_CANDIDATES=5
WARMUP_STEPS=10
EPS=0.20
MODE="centroid"
SIGMA=0.00784
BATCH_SIZE=400
STEPS=800
STEP_SIZE_INIT=0.005
STEP_SIZE_FINAL=0.001
PATIENCE_INIT=100
PATIENCE_FINAL=50
M_DIRECTIONS_START=50
M_DIRECTIONS_END=500
MIN_DELTA_INIT=1e-5
MIN_DELTA_FINAL=1e-6
WARMUP_STEP_SIZE_INIT=0.00390625
WARMUP_STEP_SIZE_FINAL=0.00196078
WARMUP_PATIENCE=$WARMUP_STEPS
WARMUP_M_DIRECTIONS_START=20
WARMUP_M_DIRECTIONS_END=50
WARMUP_MIN_DELTA=1e-5

# 循环处理每个数据集
for dataset in "${datasets[@]}"; do
    # 解析数据集配置
    set -- $dataset
    SRC_FOLDER=$1
    OUT_DIR=$2
    EMBEDDING_PATH=$3
    N_CLUSTERS=$4
    SPLIT_RATIO=$5
    CLUSTER_CORE_SIZE=$6
    MIN_CLUSTER_SIZE=$7

    echo "=========================================="
    echo "Starting Parallel Optimization"
    echo "Dataset: $SRC_FOLDER"
    echo "Output Directory: $OUT_DIR"
    echo "Embedding Path: $EMBEDDING_PATH"
    echo "N_CLUSTERS=$N_CLUSTERS SPLIT_RATIO=$SPLIT_RATIO CLUSTER_CORE_SIZE=$CLUSTER_CORE_SIZE MIN_CLUSTER_SIZE=$MIN_CLUSTER_SIZE"
    echo "Using GPUs: $N_GPUS"
    echo "=========================================="

    python "$SCRIPT_PATH" \
        --src_img_folder "$SRC_FOLDER" \
        --out_dir "$OUT_DIR" \
        --model "$MODEL_PATH" \
        --embedding_path "$EMBEDDING_PATH" \
        --split_ratio "$SPLIT_RATIO" \
        --n_clusters "$N_CLUSTERS" \
        --cluster_core_size "$CLUSTER_CORE_SIZE" \
        --min_cluster_size "$MIN_CLUSTER_SIZE" \
        --n_candidates "$N_CANDIDATES" \
        --warmup_steps "$WARMUP_STEPS" \
        --eps "$EPS" \
        --mode "$MODE" \
        --sigma "$SIGMA" \
        --batch_size "$BATCH_SIZE" \
        --n_gpus "$N_GPUS" \
        --steps "$STEPS" \
        --step_size_init "$STEP_SIZE_INIT" \
        --step_size_final "$STEP_SIZE_FINAL" \
        --patience_init "$PATIENCE_INIT" \
        --patience_final "$PATIENCE_FINAL" \
        --m_directions_start "$M_DIRECTIONS_START" \
        --m_directions_end "$M_DIRECTIONS_END" \
        --min_delta_init "$MIN_DELTA_INIT" \
        --min_delta_final "$MIN_DELTA_FINAL" \
        --warmup_step_size_init "$WARMUP_STEP_SIZE_INIT" \
        --warmup_step_size_final "$WARMUP_STEP_SIZE_FINAL" \
        --warmup_patience "$WARMUP_PATIENCE" \
        --warmup_m_directions_start "$WARMUP_M_DIRECTIONS_START" \
        --warmup_m_directions_end "$WARMUP_M_DIRECTIONS_END" \
        --warmup_min_delta "$WARMUP_MIN_DELTA"

    echo "=========================================="
    echo "Optimization Complete for: $SRC_FOLDER"
    echo "Results saved to: $OUT_DIR"
    echo "=========================================="
done
