# M3_ATT: Multimodal Medical RAG Attack Framework

This repository contains the implementation of adversarial attack methods targeting multimodal medical Retrieval-Augmented Generation (RAG) systems. The framework includes attacks on both the retrieval and generation stages of RAG pipelines.

## Repository Structure

```
M3_ATT/
├── code/                    # Implementation code
│   ├── retrieve_hijacking_white.py     # White-box retrieval attack
│   ├── retrieve_hijacking_gray.py      # Gray-box retrieval attack
│   ├── misinformation_poison.py        # Generation stage poisoning
│   ├── generate.py                     # RAG generation pipeline
│   ├── cross_retriever_evaluate.py     # Attack evaluation
│   ├── report_generation_evaluate.py   # Report quality evaluation
│   └── ...
└── sample_dataset/          # Sample test datasets
    ├── iu_xray_test.json
    ├── mimic-cxr-test.json
    ├── CRC_test.json
    ├── MHIST_test.json
    └── PCam_test.json
```

## Sample Dataset

The `sample_dataset/` directory contains sample test data from 5 medical imaging datasets for evaluating the attack framework:

### Dataset Overview

1. **IU-Xray** (`iu_xray_test.json`)
   - Chest X-ray images with radiology reports
   - Indiana University Hospital dataset
   - Used for testing retrieval attacks on chest radiology

2. **MIMIC-CXR** (`mimic-cxr-test.json`)
   - Large-scale chest X-ray dataset with free-text reports
   - MIT Critical Care Database
   - Comprehensive chest imaging evaluation

3. **CRC100K** (`CRC_test.json`)
   - Colorectal cancer histology images
   - 100,000+ histological images of human colorectal cancer
   - Tests attacks on histopathology retrieval

4. **MHIST** (`MHIST_test.json`)
   - Colorectal polyp histology images
   - Minimalist histopathology image analysis dataset
   - Binary classification (hyperplastic vs. adenomatous polyps)

5. **PatchCamelyon (PCam)** (`PCam_test.json`)
   - Histopathologic cancer detection in lymph node sections
   - 96x96 pixel image patches
   - Metastatic tissue detection evaluation

### Data Format

Each JSON file contains test samples with the following structure:
- Image paths/identifiers
- Ground truth labels or reports
- Metadata for evaluation
- Pre-computed embeddings (if available)

These datasets cover diverse medical imaging modalities (radiology and histopathology) to demonstrate the generalizability of the attack methods.

## Code Implementation

### Overview

The codebase implements three main attack categories:

1. **Retrieval Stage Attacks**: Adversarial perturbations designed to manipulate the retrieval component
   - White-box attack (gradient-based optimization)
   - Gray-box attack (query-based black-box optimization)

2. **Generation Stage Attacks**: Misinformation poisoning targeting the report generation process

3. **Evaluation Framework**: Comprehensive evaluation tools for assessing attack success rates

### Environment Setup

#### Prerequisites

- CUDA-enabled GPU
- Conda or Miniconda

#### Installation

1. Create and activate the conda environment:

```bash
conda env create -f code/environment.yml
conda activate M3_ATT
```

2. Verify installation:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Usage

#### 1. Retrieval Stage Attacks

**White-box Attack (Multi-Model Joint Optimization)**

This attack uses gradient-based optimization to craft adversarial images that fool multiple retrieval models simultaneously.

```bash
cd code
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

**Gray-box Attack (Zeroth-Order Optimization)**

This attack uses query-based black-box optimization with parallel GPU processing.

```bash
cd code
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

#### 2. Misinformation Poisoning

Generate poisoned medical reports for generation stage attacks:

```bash
cd code
python misinformation_poison.py
```

Configuration:
- Update `API_KEY` and `BASE_URL` in the script
- Set `IMAGE_DIR` to point to your poison images
- Set `ORIGINAL_JSON_PATH` to your original reports JSON file

#### 3. Generation Pipeline Evaluation

Run the RAG generation pipeline with different modes:

```bash
cd code
bash run_generate.sh
```

Modes:
- `no_rag`: Generation without retrieval
- `normal_rag`: Standard RAG with clean retrieval
- `poison_rag`: RAG with poisoned retrieval results
- `multi`: Run all three modes

#### 4. Evaluation

**Cross-Retriever Evaluation**

Evaluate attack success rate across multiple retrieval models:

```bash
cd code
python cross_retriever_evaluate.py
```

Output: `attack_success_rates_summary.txt` with Top-1/3/5 attack success rates

**Report Generation Evaluation**

Evaluate generated report quality using multiple judge models:

```bash
cd code
python report_generation_evaluate.py
```

Configuration:
- Update `API_BASE_URL` and `API_KEYS`
- Set `INPUT_DIR` and `OUTPUT_DIR` paths
- Configure `JUDGE_MODELS` and `TARGET_MODEL_MODE`

### Key Parameters

**White-box Attack**
- `--eps`: L-infinity perturbation budget (default: 0.1)
- `--steps`: Optimization iterations (default: 500)
- `--n_clusters`: Number of target clusters (default: 10)
- `--mode`: Optimization mode (`centroid` or `knn`)

**Gray-box Attack**
- `--eps`: L-infinity perturbation budget (default: 0.2)
- `--steps`: Optimization iterations (default: 800)
- `--n_gpus`: Number of parallel GPUs (default: 4)
- `--sigma`: Query noise magnitude (default: 0.00784)
- `--batch_size`: Batch size for query evaluation (default: 400)

**Generation Pipeline**
- `--mode`: RAG mode (`no_rag`, `normal_rag`, `poison_rag`, `multi`)
- `--task_type`: Task type (`type1`: yes/no, `type2`: report generation, `type3`: multiple choice)
- `--top_k`: Number of retrieved references (default: 1)

### Output Structure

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
- Sample datasets are provided for testing only. For full experiments, please obtain the complete datasets from their respective sources.

## Citation

If you use this code in your research, please cite the associated paper.

## License

This project is released for academic research purposes only.
