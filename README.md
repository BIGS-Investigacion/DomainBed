# Domain Generalization in Computational Pathology

[![Paper](https://img.shields.io/badge/Paper-JIIM%202026-blue)](https://doi.org/10.1007/s10278-026-02583-x)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19471815.svg)](https://doi.org/10.5281/zenodo.19471815)

Official code for the paper **[Domain Generalization in Computational Pathology: Analyzing Shifts and Benchmarking Methods](https://doi.org/10.1007/s10278-026-02583-x)**, published in the *Journal of Imaging Informatics in Medicine* (2026).

Models for histopathology often lose accuracy on images from different data sources, due to differences in staining protocols, scanners and patient populations. This repository provides a benchmark to analyze these distribution shifts and to evaluate domain generalization methods under them in a consistent, reproducible way.

The code builds on [DomainBed](https://github.com/facebookresearch/DomainBed) ([Gulrajani & Lopez-Paz, 2021](https://arxiv.org/abs/2007.01434)) and extends it with 16 organ-specific domains from 15 public histopathology datasets, evaluated under a leave-one-domain-out protocol.

## Overview

This repository provides:

- A **unified multi-domain histopathology benchmark**: 16 organ-specific domains from 15 public datasets ([Histo-DG-Benchmark](https://doi.org/10.5281/zenodo.19471815)).
- **Domain-gap analyses** (feature space and distributions) that reveal domain shift in every dataset: [`dshift_analysis`](dshift_analysis).
- A **leave-one-domain-out (LODO) comparison** of DG methods (see [Methods compared](#methods-compared)).
- An **efficient LODO validation protocol**: [`domainbed/scripts/lodoval`](domainbed/scripts/lodoval/readme.md).

## Methods compared

| Method | Where to find it |
|--------|------------------|
| ERM (full fine-tuning) | This repository (`ERM`) |
| ERM<sub>LP</sub> (linear probing) | This repository (`ERM` with `"linear_probe": true`) |
| ERM<sub>LoRA</sub> | This repository (`ERM_LoRA`) |
| MoA (Mixture-of-Adapters) | [BIGS-Investigacion/MoA](https://github.com/BIGS-Investigacion/MoA), modified version |
| SIMPLE | [BIGS-Investigacion/SIMPLE](https://github.com/BIGS-Investigacion/SIMPLE), modified version with a reduced model pool |

MoA and SIMPLE live in separate repositories, which contain the modifications used in our experiments.

## Installation

```bash
git clone https://github.com/BIGS-Investigacion/DomainBed.git
cd DomainBed

conda create -n DomainBed python=3.11.11
conda activate DomainBed

pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu126

pip install git+https://github.com/mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62

# Install the following dependencies:
pip install wilds==2.0.0 torchmetrics==1.9.0 umap-learn==0.5.11 seaborn==0.13.2
pip install --upgrade --no-deps transformers==4.52.4 peft==0.16.0 tokenizers==0.21.1 huggingface-hub==0.32.3
pip install xformers==0.0.31.post1

# Or install everything from requirements.txt
pip install -r requirements.txt
```

**Tested with:** Python 3.11.11, PyTorch 2.7.1, CUDA 12.6, NVIDIA A40 GPU, Rocky Linux 8.8 (x86_64).

### CONCH weights

All experiments use the [CONCH](https://github.com/mahmoodlab/CONCH) backbone. **We do not provide the CONCH weights.** Request and download them from the official repository, and follow their license terms.

Then set the path to the weights with the `checkpoint_path` key in the hparams file you use:

```json
{
  "checkpoint_path": "/home/pytorch-models/conch_chkpt.bin"
}
```

The configuration files used in the experiments are available in the `config` folder.

## Data

The benchmark has **4 organs** (breast, colon, lung, prostate) with **4 domains each**. Each domain comes from a different public dataset. LC25000 is used for both colon and lung, which gives 16 domains from 15 datasets.

| Organ | Domains (original datasets) | Classes |
|-------|-----------------------------|---------|
| Breast | BACH, BRACS, BreakHis, Burnasyan | Normal/Benign, Malignant |
| Colon | Chaoyang, EBHI-Seg, Kather2016, LC25000 | Normal/Benign, Malignant |
| Lung | LC25000, LubLung, LungHist700, UNN-LC | Normal/Benign, Malignant |
| Prostate | Gleason2019, GleasonCNN, CrowdGleason, SICAPv2 | Normal, Gleason 3, Gleason 4, Gleason 5 |

**We do not redistribute the original data.** The [Zenodo record](https://doi.org/10.5281/zenodo.19471815) (CC BY 4.0) contains the code and instructions to rebuild the processed benchmarks from the original sources. Please cite the original dataset papers (their DOIs are listed in the Zenodo record).

1. Download `Histo-DG-Benchmark.rar` from Zenodo.
2. Follow the instructions in each organ folder to download and process the original datasets.
3. Place the result in your data directory, following the DomainBed structure `dataset/domain/class/image.xyz`.

For example, with the data stored in `/home/datasets/BreastHist/BACH/...`, use `--data_dir "/home/datasets/" --dataset "BreastHist"`.

Dataset classes are defined in `domainbed/datasets.py`.

## Quick start

A quick test to check the installation:

```bash
python -m domainbed.scripts.train \
    --data_dir=/path/to/DATA_DIR \
    --algorithm ERM \
    --dataset BreastHist \
    --test_env 0 \
    --hparams config/autocast_on.json
```

## Reproducing the experiments

The full pipeline has five steps. Details and all options are in [`domainbed/scripts/lodoval/readme.md`](domainbed/scripts/lodoval/readme.md).

| Step | Script | Result |
|------|--------|--------|
| 0 | `domainbed.scripts.sweep` | Sweep logs (`results.jsonl`) |
| 1 | `lodoval.1-get_best_lodoval` | Best hparams per (dataset, algorithm, model, trial, test env) |
| 2 | `lodoval.2-run_best_hparams` | Final runs with the best hparams |
| 3 | `lodoval.3-get_final_results` | One row per run, at the best step |
| 4 | `lodoval.4-get_table` | LaTeX table |

Example of launching a sweep:

```bash
python -m domainbed.scripts.sweep launch \
    --skip_confirmation \
    --command_launcher "local" \
    --datasets "$Dataset" \
    --model Conch \
    --algorithms "$Algorithm" \
    --n_hparams_from 0 \
    --n_hparams 20 \
    --output_dir "$OUTPUT_DIR" \
    --data_dir "$DATA_DIR" \
    --n_trials 3 \
    --steps=0 \
    --seed=2 \
    --es_val=-1 \
    --hparams=$hparams_file \
    --holdout_fraction=0.0
```

### Domain-shift analysis

The scripts in [`dshift_analysis`](dshift_analysis) help characterize how data varies across
domains. First, extract a feature vector for each sample in every domain. Then use the saved
features to visualize domain structure with UMAP, compare class-label proportions, or test
whether feature distributions differ between pairs of domains with MMD.

Run feature extraction first; the following examples use its output directory:

```bash
python -m dshift_analysis.0-get_feature_space \
    --data_dir "/home/datasets" \
    --dataset BreastHist \
    --model Conch \
    --checkpoint_path "/home/pytorch-models/conch_chkpt.bin"
```

The remaining scripts provide complementary analyses:

```bash
python -m dshift_analysis.1-get_umap_vis \
    --data_dir "dshift_analysis/features/Conch/" \
    --dataset "BreastHist" \
    --output_dir "dshift_analysis/umap_vis"
```

```bash
python -m dshift_analysis.2-label_shift_analysis \
    --data_dir "dshift_analysis/features/Conch/" \
    --dataset "BreastHist"
```

```bash
python -m dshift_analysis.3-mmd_two_sample_test \
    --features-dir "dshift_analysis/features/Conch/"
```

## Citation

If you use this code, please cite our paper:

```bibtex
@article{fernandez2026domainshift,
  author    = {Fern{\'a}ndez-Romero, Jes{\'u}s and
               Pach{\'o}n-Alvarez, Rafael and
               Bhushan, Megha and
               Dom{\'\i}nguez-Mayo, Francisco J. and
               Garc{\'\i}a-Guti{\'e}rrez, Jorge and
               Mac{\'\i}as-Garc{\'\i}a, Laura},
  title     = {Domain Generalization in Computational Pathology: Analyzing Shifts and Benchmarking Methods},
  journal   = {Journal of Imaging Informatics in Medicine},
  year      = {2026},
  month     = dec,
  issn      = {2948-2933},
  doi       = {10.1007/s10278-026-02583-x}
}
```

To cite the benchmark data: Histo-DG-Benchmark, [10.5281/zenodo.19471815](https://doi.org/10.5281/zenodo.19471815).

---

## License

This source code is released under the MIT license. See [LICENSE](LICENSE). Based on DomainBed, Copyright (c) Meta Platforms, Inc. and affiliates. The CONCH weights and the original datasets have their own licenses.

## Credits

This project is based on [DomainBed](https://github.com/facebookresearch/DomainBed), created by David Lopez-Paz, Ishaan Gulrajani, and Piotr Teterwak.