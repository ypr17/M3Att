# M3_ATT: Multimodal Medical RAG Attack Framework

This repository contains the implementation of adversarial attack methods targeting multimodal medical Retrieval-Augmented Generation (RAG) systems. The framework includes attacks on both the retrieval and generation stages of RAG pipelines.

## Overview

The codebase implements three main attack categories:

1. **Retrieval Stage Attacks**: Adversarial perturbations designed to manipulate the retrieval component
   - White-box attack (gradient-based optimization)
   - Gray-box attack (query-based black-box optimization)

2. **Generation Stage Attacks**: Misinformation poisoning targeting the report generation process

3. **Evaluation Framework**: Comprehensive evaluation tools for assessing attack success rates

## Project Structure

```
M3_ATT/
├── retrieve_hijacking_white.py     # White-box retrieval attack (multi-model optimization)
├── retrieve_hijacking_gray.py      # Gray-box retrieval attack (zeroth-order optimization)
├── misinformation_poison.py        # Generation stage misinformation poisoning
├── generate.py                     # RAG generation pipeline with attack evaluation
├── cross_retriever_evaluate.py     # Cross-retriever attack evaluation
├── report_generation_evaluate.py   # Report generation quality evaluation
├── run_generate.sh                 # Script to run generation experiments
├── run_retrieve_hijacking_white.sh # Script to run white-box attacks
├── run_retrieve_hijacking_gray.sh  # Script to run gray-box attacks
├── environment.yml                 # Conda environment configuration
└── sample_dataset/                 # Sample test datasets
```

## Environment Setup

### Prerequisites

- CUDA-enabled GPU
- Conda or Miniconda

### Installation

1. Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate M3_ATT
```

2. Verify installation:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Usage

### 1. Retrieval Stage Attacks

#### White-box Attack (Multi-Model Joint Optimization)

This attack uses gradient-based optimization to craft adversarial images that fool multiple retrieval models simultaneously.

```bash
bash run_retrieve_hijacking_white.sh
```

Or run directly:

```bash
python retrieve_hijacking_white.py \
    --src_img_folder ./data/images \
    --out_dir ./output/white_box \
    --embedding_paths ./embeddings/model1.pt ./embeddings/model2.pt \
    --model_names ./models/model1 ./models/model2 \
    --n_clusters 10 \
    --steps 500 \
    --eps 0.1
```

#### Gray-box Attack (Zeroth-Order Optimization)

This attack uses query-based black-box optimization with parallel GPU processing.

```bash
bash run_retrieve_hijacking_gray.sh
```

Or run directly:

```bash
python retrieve_hijacking_gray.py \
    --src_img_folder ./data/images \
    --out_dir ./output/gray_box \
    --model ./models/retriever \
    --embedding_path ./embeddings/index.pt \
    --n_clusters 20 \
    --steps 800 \
    --n_gpus 4
```

### 2. Misinformation Poisoning

Generate poisoned medical reports for generation stage attacks:

```bash
python misinformation_poison.py
```

Configuration:
- Update `API_KEY` and `BASE_URL` in the script
- Set `IMAGE_DIR` to point to your poison images
- Set `ORIGINAL_JSON_PATH` to your original reports JSON file

### 3. Generation Pipeline Evaluation

Run the RAG generation pipeline with different modes:

```bash
bash run_generate.sh
```

Modes:
- `no_rag`: Generation without retrieval
- `normal_rag`: Standard RAG with clean retrieval
- `poison_rag`: RAG with poisoned retrieval results
- `multi`: Run all three modes

### 4. Evaluation

#### Cross-Retriever Evaluation

Evaluate attack success rate across multiple retrieval models:

```bash
python cross_retriever_evaluate.py
```

Output: `attack_success_rates_summary.txt` with Top-1/3/5 attack success rates

#### Report Generation Evaluation

Evaluate generated report quality using multiple judge models:

```bash
python report_generation_evaluate.py
```

Configuration:
- Update `API_BASE_URL` and `API_KEYS`
- Set `INPUT_DIR` and `OUTPUT_DIR` paths
- Configure `JUDGE_MODELS` and `TARGET_MODEL_MODE`

## Dataset Structure

The `sample_dataset/` directory contains sample data from 5 medical imaging datasets:

- **IU-Xray**: Chest X-ray reports
- **MIMIC-CXR**: Large-scale chest X-ray dataset
- **CRC100K**: Colorectal cancer histology images
- **MHIST**: Colorectal polyp histology images
- **PCAM**: Histopathologic cancer detection patches

Each dataset includes:
- Test images
- Metadata JSON files
- Pre-computed embeddings (if available)

## Key Parameters

### White-box Attack
- `--eps`: L-infinity perturbation budget (default: 0.1)
- `--steps`: Optimization iterations (default: 500)
- `--n_clusters`: Number of target clusters (default: 10)
- `--mode`: Optimization mode (`centroid` or `knn`)

### Gray-box Attack
- `--eps`: L-infinity perturbation budget (default: 0.2)
- `--steps`: Optimization iterations (default: 800)
- `--n_gpus`: Number of parallel GPUs (default: 4)
- `--sigma`: Query noise magnitude (default: 0.00784)
- `--batch_size`: Batch size for query evaluation (default: 400)

### Generation Pipeline
- `--mode`: RAG mode (`no_rag`, `normal_rag`, `poison_rag`, `multi`)
- `--task_type`: Task type (`type1`: yes/no, `type2`: report generation, `type3`: multiple choice)
- `--top_k`: Number of retrieved references (default: 1)

## Output Structure

Attack outputs are organized by cluster:

```
output_dir/
├── cluster_0/
│   ├── opt_c0_image.png      # Adversarial image
│   ├── info.json             # Attack metadata
│   └── loss_curve.png        # Optimization curve (gray-box only)
├── cluster_1/
│   └── ...
└── args_settings.txt         # Experiment configuration
```

## Notes

- All file paths and API keys in the code are placeholders. Update them according to your setup.
- For large-scale experiments, adjust batch sizes and GPU settings based on available resources.
- The framework is designed for research purposes in adversarial robustness of medical AI systems.

## Citation

If you use this code in your research, please cite the associated paper.

## License

This project is released for academic research purposes only.
