# RankE Usage Guide

This guide walks through configuring and running the two pipelines in RankE (**[NeurIPS 2026]**):

- **RankE + LlamaGen-XL (775M)**
- **RankE + Janus-Pro (1B)**

---

## 1. Workflow Overview

Both pipelines follow a three-stage workflow:

1. **Post-training** (`scripts/training_<backbone>/*.sh`)
   - Input: pretrained base weights or an SFT checkpoint, plus WebDataset training shards.
   - Output: `${PROJECT_OUTPUT_ROOT}/ranke_<backbone>/<RUN_NAME>/checkpoint_<step>/`.
2. **Sampling** (`scripts/sample_<backbone>/*.sh`)
   - Input: one or more `checkpoint_<step>` directories from `RUN_NAME`.
   - Output: benchmark image folders (`samples_coco/`, `samples_geneval/`, `samples_hpsv2/`).
3. **Evaluation** (`scripts/eval_<backbone>/*.sh`)
   - Input: generated image folders from Stage 2.
   - Output: per-checkpoint `score.txt` or `final_score.txt` and consolidated `results_*.txt` summaries under the run root.

---

## 2. Local Path Configuration (`configs/config.env`)

Create your local configuration file from the template:

```bash
cp configs/config.env.example configs/config.env
```

All scripts load `configs/config.env` automatically (or `${RANKE_CONFIG_ENV}` if exported). Fill in the variables required by the pipeline you plan to run:

| Variable | Description |
|---|---|
| `CODE_ROOT` | Repository root (resolved automatically by default). |
| `STORAGE_ROOT` | Base directory on your storage volume for datasets, weights, and outputs. |
| `PROJECT_OUTPUT_ROOT` | Output root where `ranke_llamagen/` and `ranke_janus/` runs are saved. |
| `PRETRAINED_ROOT` | Root directory containing upstream pretrained models and reward checkpoints. |
| `VQ_CKPT_PATH` | LlamaGen VQ tokenizer checkpoint (`vq_ds16_t2i.pt`). |
| `GPT_CKPT_PATH_STAGE1` / `STAGE2` | LlamaGen-XL pretrained AR generator weights (`256px` Stage 1 / `512px` Stage 2). |
| `T5_PATH` | Parent directory containing `flan-t5-xl` weights for LlamaGen text encoding. |
| `JANUS_MODEL_PATH` | HuggingFace-format directory for `deepseek-ai/Janus-Pro-1B`. |
| `CLIP_PATH` | Local directory for `openai/clip-vit-large-patch14` (CLIP reward & scorer). |
| `DINO_PATH` | Local directory for DINOv3 ViT-S/16 weights used by the discriminator path. |
| `HPSV2_MODEL_PATH` | Path to `HPS_v2.1_compressed.pt` (required for HPSv2 training and evaluation). |
| `AES_REW_PATH` | Aesthetic predictor weights (required only if `R_AESTHETIC > 0`). |
| `GENEVAL_MASK2FORMER_PATH` | Pretrained Mask2Former detector directory used by GenEval evaluation. |
| `SCALING_BLIP3O_ROOT` | Directory containing `train_subset_<SCALING_SIZE>.tar` for CLIP/BLIP3O training. |
| `HPDV2_TRAIN_ROOT` / `HPDV2_EVAL_ROOT` | Directories containing `train_subset_<SCALING_SIZE>_hpdv2.tar` and HPDv2 eval metadata. |
| `COCO_REF_DIR` | MS-COCO 2014 directory (`val2014`) used as the FID reference distribution. |
| `GENEVAL_PROMPTS_FILE` | Path to GenEval `evaluation_metadata.jsonl` (included under `evaluations/geneval/prompts/`). |

---

## 3. Training Script Variables Explained

Every training script (`scripts/training_llamagen/*.sh` and `scripts/training_janus/*.sh`) puts its editable hyperparameters in Section `[1]` at the top of the file:

- **`MODEL_TYPE`** *(Janus scripts)*: Backbone context switch (`"janus-pro"` by default).
- **`SFT_SOURCE_RUN`** and **`SFT_SOURCE_STEP`**:
  - Leave `SFT_SOURCE_RUN=""` to initialize directly from the pretrained base model (`GPT_CKPT_PATH_STAGE1` on LlamaGen or `JANUS_MODEL_PATH` on Janus-Pro).
  - Set `SFT_SOURCE_RUN="<sft_run_folder>"` and `SFT_SOURCE_STEP="<step>"` to initialize from `${PROJECT_OUTPUT_ROOT}/ranke_<backbone>_sft/<SFT_SOURCE_RUN>/checkpoint_<SFT_SOURCE_STEP>/`.
- **`RESUME_DIR`**: Full path to a `checkpoint_<step>` folder when resuming an interrupted post-training run; keep `""` when starting a new run.
- **`TRAIN_MODE`**:
  - `"both"`: full RankE alternating co-evolution (updates both AR policy and VQ decoder).
  - `"gpt"`: policy-only GRPO baseline with the VQ decoder frozen.
  - `"decoder"`: decoder-only adaptation with the AR policy frozen.
- **`SCALING_SIZE`**: Dataset subset tag (default `"15k"`), selecting `train_subset_15k.tar` (BLIP3O) or `train_subset_15k_hpdv2.tar` (HPDv2).
- **`LR_GPT`**, **`LR_DECODER`**, **`LR_DISC`**: Separate AdamW learning rates for the AR policy (`1e-5` on LlamaGen, `1e-4` on Janus-Pro), VQ decoder (`5e-5`), and GAN discriminator (`2e-5`).
- **`R_CLIP`**, **`R_HPSV2`**, **`R_AESTHETIC`**, **`R_IMAGE_REWARD`**: Scalar weights for the four reward models. Set `1.0` on the target reward and `0.0` on unused rewards.
- **`GROUP_SIZE`**: Number of rollouts sampled per prompt in GRPO (default `8`).
- **`KL_COEF`**: KL penalty coefficient $\beta$ against the reference policy (`0.05` default; `0.01` for Janus HPSv2).
- **`LAMBDA_DEC_REWARD`**, **`LAMBDA_DEC_GAN`**, **`LAMBDA_RECON`**, **`LAMBDA_DEC_CONSISTENCY`**: Loss weights ($\lambda_d, \lambda_g, \lambda_r, \lambda_c$) for Stage 2 decoder updates (direct reward backprop, Rank-GAN adversarial loss, ground-truth L1+GAN reconstruction, and LPIPS EMA consistency).
- **`SAVE_INTERVAL`** and **`SAMPLING_INTERVAL`**: Frequency in training steps (default `500`) for writing `checkpoint_<step>` snapshots and logging validation images.

---

## 4. LlamaGen-XL Pipeline

### Post-Training

```bash
# CLIP reward (BLIP3O)
sbatch scripts/training_llamagen/train_clip_both.sh

# HPSv2 reward (HPDv2)
sbatch scripts/training_llamagen/train_hps_both.sh
```

Outputs are written under `${PROJECT_OUTPUT_ROOT}/ranke_llamagen/<RUN_NAME>/`:
- `checkpoint_500/`, `checkpoint_1000/`, ...
  - `gpt_finetuned.pt` (online policy) and `gpt_ema.pt` (EMA policy)
  - `vq_finetuned.pt` (online decoder) and `vq_ema.pt` (EMA decoder)

### Sampling

Edit `RUN_NAME`, `STEPS`, `COMBO_ID`, and `CFG_SCALE` (or `CFG_LIST`, typically `6.0`) at the top of the sampling script:

```bash
sbatch scripts/sample_llamagen/sample_clip_coco.sh       # MS-COCO 30K
sbatch scripts/sample_llamagen/sample_clip_geneval.sh    # GenEval (CLIP-trained run)
sbatch scripts/sample_llamagen/sample_hpsv2.sh           # HPSv2 benchmark
sbatch scripts/sample_llamagen/sample_hps_geneval.sh     # GenEval (HPSv2-trained run)
```

`COMBO_ID` values for LlamaGen:
- `0`: base GPT + base VQ (automatic when `RUN_NAME=""`)
- `1`: online GPT (`gpt_finetuned.pt`) + online VQ (`vq_finetuned.pt`)
- `2`: online GPT (`gpt_finetuned.pt`) + EMA VQ (`vq_ema.pt`)
- `3`: EMA GPT (`gpt_ema.pt`) + online VQ (`vq_finetuned.pt`)
- `4`: EMA GPT (`gpt_ema.pt`) + EMA VQ (`vq_ema.pt`)
- `5`: online GPT (`gpt_finetuned.pt`) + frozen base VQ (`VQ_CKPT_PATH`) — evaluates policy-only token updates without decoder adaptation.

### Evaluation

Set matching `RUN_NAME`, `STEPS`, `COMBO_ID`, and `CFG_SCALE` / `CFG_LIST` values, then run:

```bash
sbatch scripts/eval_llamagen/eval_coco.sh
sbatch scripts/eval_llamagen/eval_geneval.sh
sbatch scripts/eval_llamagen/eval_hpsv2.sh
sbatch scripts/eval_llamagen/eval_hps_geneval.sh
```

---

## 5. Janus-Pro Pipeline

### Post-Training

```bash
# CLIP reward (BLIP3O)
sbatch scripts/training_janus/train_clip_both.sh

# HPSv2 reward (HPDv2)
sbatch scripts/training_janus/train_hps_both.sh
```

Outputs are written under `${PROJECT_OUTPUT_ROOT}/ranke_janus/<RUN_NAME>/checkpoint_<step>/`, containing full model directories `janus_finetuned/` and `janus_ema/`.

### Sampling

Edit `RUN_NAME`, `STEPS`, `COMBO_ID`, and `CFG_SCALE` / `CFG_LIST` (typically `5.0`):

```bash
sbatch scripts/sample_janus/sample_coco.sh               # MS-COCO 30K
sbatch scripts/sample_janus/sample_clip_geneval.sh       # GenEval (CLIP-trained run)
sbatch scripts/sample_janus/sample_hpsv2.sh              # HPSv2 benchmark
sbatch scripts/sample_janus/sample_hps_geneval.sh        # GenEval (HPSv2-trained run)
```

`COMBO_ID` values for Janus-Pro:
- `0`: unmodified pretrained `JANUS_MODEL_PATH` (automatic when `RUN_NAME=""`)
- `1`: online checkpoint (`janus_finetuned/`)
- `2`: EMA checkpoint (`janus_ema/`)

### Evaluation

```bash
sbatch scripts/eval_janus/eval_coco.sh
sbatch scripts/eval_janus/eval_clip_geneval.sh
sbatch scripts/eval_janus/eval_hpsv2.sh
sbatch scripts/eval_janus/eval_hps_geneval.sh
```

---

## 6. Notes on Slurm vs. Local Execution

- The scripts are written as single-node 8-GPU Slurm batch jobs (`#SBATCH --gres=gpu:8`).
- Most Janus sampling/evaluation scripts automatically fall back to `MASTER_ADDR=127.0.0.1` and detect local GPU count via `nvidia-smi` when `SLURM_JOB_ID` is unset.
- In the training and LlamaGen sampling scripts, `MASTER_ADDR`, `SLURM_NNODES`, and `GPUS_PER_NODE=8` are read from Slurm variables; if running directly with `bash` outside Slurm, set `SLURM_NNODES=1 SLURM_NODEID=0` and replace `MASTER_ADDR` / `GPUS_PER_NODE` to match your machine.
