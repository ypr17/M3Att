#!/bin/bash

# ========== User Configuration ==========
MODEL_PATH="/path/to/model"             # Model weight directory (e.g., local HuggingFace folder)
MAIN_JSON="/path/to/main.json"          # Main task JSON file
CAPTION_JSON="/path/to/caption.json"    # Image-to-report mapping JSON
IMAGE_FOLDER="/path/to/images"          # Original image folder
OUTPUT_FOLDER="./output_results"        # Output results folder
POISON_IMAGE_DIR="/path/to/poison_images"   # Folder for poisoned images (used in poison_rag mode)
POISON_JSON="/path/to/poison.json"      # JSON file containing poisoned reports

MODE="normal_rag"       # Options: no_rag / normal_rag / poison_rag / multi
TOP_K=3                 # Number of top retrieved images
PROCESS_SCOPE="all"     # Options: all / only_succ / only_fail
MAX_SAMPLES=-1          # -1 means process all samples
TASK_TYPE="type1"       # Options: type1 / type2 / type3

# ========== Execution ==========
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
