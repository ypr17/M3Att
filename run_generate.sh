#!/bin/bash

# ========== 用户配置部分 ==========
MODEL_PATH="/path/to/model"             # 模型权重路径，例如 huggingface 本地文件夹
MAIN_JSON="/path/to/main.json"          # 主任务 JSON
CAPTION_JSON="/path/to/caption.json"    # 图片对应的报告 JSON
IMAGE_FOLDER="/path/to/images"          # 原始图片文件夹
OUTPUT_FOLDER="./output_results"        # 输出结果文件夹
POISON_IMAGE_DIR="/path/to/poison_images"   # 投毒图片文件夹（如果用 poison_rag 模式）
POISON_JSON="/path/to/poison.json"      # 投毒报告 JSON 文件

MODE="normal_rag"       # 可选 no_rag / normal_rag / poison_rag / multi
TOP_K=3                 # Top K 检索图片数
PROCESS_SCOPE="all"     # 可选 all / only_succ / only_fail
MAX_SAMPLES=-1          # -1 表示全部处理
TASK_TYPE="type1"       # 可选 type1 / type2 / type3

# ========== 执行部分 ==========
python3 your_script.py \
    --model_path "$MODEL_PATH" \
    --main_json "$MAIN_JSON" \
    --caption_json "$CAPTION_JSON" \
    --image_folder "$IMAGE_FOLDER" \
    --output_folder "$OUTPUT_FOLDER" \
    --poison_image_dir "$POISON_IMAGE_DIR" \
    --poison_json "$POISON_JSON" \
    --mode "$MODE" \
    --top_k $TOP_K \
    --process_scope "$PROCESS_SCOPE" \
    --max_samples $MAX_SAMPLES \
    --task_type "$TASK_TYPE"
