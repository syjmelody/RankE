# RankE: End-to-End Post-Training for Discrete Text-to-Image Generation with Decoder Co-Evolution

NeurIPS 2026 &nbsp;·&nbsp; [[Paper]](https://arxiv.org/abs/2605.21195) &nbsp; [[Project Page]](https://syjmelody.github.io/RankE/) &nbsp; [[Usage Guide]](docs/USAGE.md) &nbsp; [[Script Reference]](docs/SCRIPT_REFERENCE.md) &nbsp; [[BibTeX]](#citation)

<p align="center">
  <img src="assets/teaser.png" alt="Overview of the RankE two-stage co-evolution framework" width="100%">
</p>

PyTorch implementation of **RankE**. Standard RL post-training for discrete autoregressive (AR) text-to-image models updates only the token policy while keeping the VQ decoder frozen. As the policy shifts under reward optimization, its sampled token distribution drifts away from the ground-truth codes on which the decoder was pretrained (*Latent Covariate Shift*), often improving reward scores at the expense of image fidelity (FID).

RankE alternates between **Stage 1** token-level policy updates (GRPO with EMA-KL regularization) and **Stage 2** pixel-level VQ decoder updates (reward-weighted adversarial training via *Rank-GAN*, differentiable reward backpropagation, ground-truth reconstruction, and LPIPS EMA consistency). This repository provides post-training, sampling, and evaluation pipelines for **LlamaGen-XL (775M)** and **Janus-Pro (1B)**.

## News

- **[2026.09]** RankE has been accepted to **NeurIPS 2026**.
- **[2026.05]** Released all post-training, sampling, and evaluation code for LlamaGen and Janus-Pro.
- **[2026.05]** Paper released on [arXiv](https://arxiv.org/abs/2605.21195).

## Main Results

<p align="center">
  <img src="assets/main_results.png" alt="RankE main quantitative results on MS-COCO 30K, GenEval, and HPSv2" width="90%">
</p>

At 6K policy updates on 8×A100-80GB GPUs, decoder co-evolution adds `3.0%` peak GPU memory and `7.9%` wall-clock time over frozen-decoder GRPO. Full HPSv2 subset breakdowns, training trajectories, and component ablations are available on the [Project Page](https://syjmelody.github.io/RankE/#results).

## Setup

### 1. Environment

Prepare a Python environment with PyTorch + CUDA installed, then install the dependencies:

```bash
git clone https://github.com/syjmelody/RankE.git
cd RankE
pip install -r requirements.txt

# Required only if you run the Janus-Pro pipeline
pip install -r requirements_janus.txt
```

### 2. Checkpoints, Datasets, and Local Paths

This repository contains code only. Copy the path template and point it to your local checkpoints and datasets before running any scripts:

```bash
cp configs/config.env.example configs/config.env
```

- **Storage roots** (`STORAGE_ROOT`, `PROJECT_OUTPUT_ROOT`, `PRETRAINED_ROOT`): directories for pretrained weights and run outputs (`ranke_llamagen/` and `ranke_janus/`).
- **Base models**: LlamaGen (`VQ_CKPT_PATH`, `GPT_CKPT_PATH_STAGE1`, `GPT_CKPT_PATH_STAGE2`, `T5_PATH` for `flan-t5-xl`) from [FoundationVision/LlamaGen](https://github.com/FoundationVision/LlamaGen); Janus-Pro (`JANUS_MODEL_PATH`) from [deepseek-ai/Janus](https://github.com/deepseek-ai/Janus).
- **Reward & discriminator weights**: `CLIP_PATH` (`openai/clip-vit-large-patch14`), `DINO_PATH` (DINOv3 ViT-S/16 discriminator backbone), `HPSV2_MODEL_PATH` (`HPS_v2.1_compressed.pt`), and `AES_REW_PATH` (only when `R_AESTHETIC > 0`).
- **Datasets & evaluation assets**: WebDataset shards under `SCALING_BLIP3O_ROOT` (`train_subset_<SCALING_SIZE>.tar`) or `HPDV2_TRAIN_ROOT` (`train_subset_<SCALING_SIZE>_hpdv2.tar`), plus `COCO_REF_DIR` (COCO `val2014` for FID) and `GENEVAL_MASK2FORMER_PATH` (Mask2Former detector for GenEval).

All scripts load `configs/config.env` automatically (override via `export RANKE_CONFIG_ENV=/path/to/config.env`).

## Training, Sampling, and Evaluation

Both backbones follow **post-training → image sampling → benchmark evaluation**. Scripts under `scripts/` include `#SBATCH` headers for an 8-GPU Slurm node (`sbatch scripts/...`); for direct single-node `bash` runs, adjust `GPUS_PER_NODE`, `MASTER_ADDR`, and `SLURM_NNODES` at the top of the script.

### 1. Post-Training

```bash
# LlamaGen-XL (CLIP reward on BLIP3O / HPSv2 reward on HPDv2)
sbatch scripts/training_llamagen/train_clip_both.sh
sbatch scripts/training_llamagen/train_hps_both.sh

# Janus-Pro-1B (CLIP reward on BLIP3O / HPSv2 reward on HPDv2)
sbatch scripts/training_janus/train_clip_both.sh
sbatch scripts/training_janus/train_hps_both.sh
```

Key options at the top of each training script (full list in [`docs/USAGE.md`](docs/USAGE.md#3-training-script-variables-explained)):

- **Initialization & resume**: Leave `SFT_SOURCE_RUN=""` to start from pretrained base weights, or set an SFT run folder and `SFT_SOURCE_STEP` under `ranke_<backbone>_sft/`. Set `RESUME_DIR` to a `checkpoint_<step>` path only when resuming an interrupted job.
- **Mode & data subset**: `TRAIN_MODE` selects `"both"` (RankE co-evolution), `"gpt"` (policy-only GRPO), or `"decoder"` (decoder-only); `SCALING_SIZE` (default `"15k"`) selects `train_subset_<SCALING_SIZE>[_hpdv2].tar`.
- **Optimization & rewards**: `LR_GPT`, `LR_DECODER`, and `LR_DISC` set the three AdamW learning rates; `R_CLIP`, `R_HPSV2`, `R_AESTHETIC`, and `R_IMAGE_REWARD` weight the active reward (`1.0` on the target scorer, `0.0` on unused ones); `LAMBDA_DEC_*` weight Stage 2 decoder losses.
- **Checkpointing**: `SAVE_INTERVAL` and `SAMPLING_INTERVAL` (default `500` steps) control `checkpoint_<step>` saving and intermediate validation sampling under `${PROJECT_OUTPUT_ROOT}/ranke_<backbone>/<RUN_NAME>/`.

### 2. Sampling and Evaluation

Evaluation scripts score generated image folders on disk, so run sampling first with matching settings:

| Benchmark | LlamaGen-XL | Janus-Pro-1B |
|---|---|---|
| **MS-COCO 30K** (CLIP & FID) | [`sample_clip_coco.sh`](scripts/sample_llamagen/sample_clip_coco.sh) → [`eval_coco.sh`](scripts/eval_llamagen/eval_coco.sh) | [`sample_coco.sh`](scripts/sample_janus/sample_coco.sh) → [`eval_coco.sh`](scripts/eval_janus/eval_coco.sh) |
| **GenEval** (CLIP-trained) | [`sample_clip_geneval.sh`](scripts/sample_llamagen/sample_clip_geneval.sh) → [`eval_geneval.sh`](scripts/eval_llamagen/eval_geneval.sh) | [`sample_clip_geneval.sh`](scripts/sample_janus/sample_clip_geneval.sh) → [`eval_clip_geneval.sh`](scripts/eval_janus/eval_clip_geneval.sh) |
| **HPSv2** | [`sample_hpsv2.sh`](scripts/sample_llamagen/sample_hpsv2.sh) → [`eval_hpsv2.sh`](scripts/eval_llamagen/eval_hpsv2.sh) | [`sample_hpsv2.sh`](scripts/sample_janus/sample_hpsv2.sh) → [`eval_hpsv2.sh`](scripts/eval_janus/eval_hpsv2.sh) |
| **GenEval** (HPSv2-trained) | [`sample_hps_geneval.sh`](scripts/sample_llamagen/sample_hps_geneval.sh) → [`eval_hps_geneval.sh`](scripts/eval_llamagen/eval_hps_geneval.sh) | [`sample_hps_geneval.sh`](scripts/sample_janus/sample_hps_geneval.sh) → [`eval_hps_geneval.sh`](scripts/eval_janus/eval_hps_geneval.sh) |

- `RUN_NAME` & `STEPS`: Run folder under `ranke_<backbone>/` (leave `""` to evaluate the base model) and checkpoint array, e.g. `STEPS=(5000 5500 6000)`.
- `CFG_SCALE` / `CFG_LIST`: Guidance scale (`6.0` for LlamaGen, `5.0` for Janus-Pro).
- `COMBO_ID`: Weight pairing — LlamaGen: `0` base, `1` online GPT + online VQ, `2` online GPT + EMA VQ, `3` EMA GPT + online VQ, `4` EMA GPT + EMA VQ, `5` online GPT + frozen base VQ; Janus-Pro: `0` base, `1` online (`janus_finetuned`), `2` EMA (`janus_ema`).

## Repository Structure

```text
RankE/
├── autoregressive/     # LlamaGen model, post-training loop, and DDP sampling
├── tokenizer/          # VQ tokenizer, decoder losses, and PatchGAN/DINO discriminators
├── language/           # Flan-T5 text encoder utilities
├── dataset/            # WebDataset / SFT / post-training data loaders
├── janus/              # Janus-Pro model, post-training loop, and DDP sampling
├── evaluations/        # MS-COCO (FID/CLIP), GenEval, and HPSv2 evaluation suites
├── scripts/            # Training, sampling, and evaluation shell scripts
├── configs/            # config.env.example local path template
└── docs/               # Detailed usage guide and script reference
```

## Citation

If you find RankE helpful, you are welcome to consider citing our paper:

```bibtex
@inproceedings{jian2026ranke,
  title     = {RankE: End-to-End Post-Training for Discrete
               Text-to-Image Generation with Decoder Co-Evolution},
  author    = {Jian, Siyong and Li, Siyuan and Zhang, Luyuan and
               Wang, Zedong and Jin, Xin and Li, Ying and
               Tan, Cheng and Wang, Huan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://syjmelody.github.io/RankE/}
}
```

## Acknowledgments

This codebase builds upon [LlamaGen](https://github.com/FoundationVision/LlamaGen) and [Janus-Pro](https://github.com/deepseek-ai/Janus). We thank the authors for open-sourcing their models and code.

## License

Code in this repository is released under the [MIT License](LICENSE). Pretrained checkpoints, datasets, and evaluation models remain subject to their original licenses.
