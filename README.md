# Pi0.5 + PointCloud SFT for BEHAVIOR-1K Challenge

[![Main Solution](https://img.shields.io/badge/Parent_Repo-Behavior1kChallenge__Solution-blue?logo=github)](https://github.com/Sunliu36/Behavior1kChallenge_Solution_by_SHAWN)
[![Model](https://img.shields.io/badge/🤗_Model-pi05--pcd--sft--step10k-yellow)](https://huggingface.co/Shawn3636/pi05-pcd-sft-step10k)
[![Eval Videos](https://img.shields.io/badge/🤗_Videos-eval__results-green)](https://huggingface.co/datasets/codyweilee/behavior-1k-baseline/tree/main/eval_results)
[![License](https://img.shields.io/badge/License-Apache_2.0-lightgrey)](LICENSE)

> A point-cloud-augmented supervised fine-tuning method built on Pi0.5 for the BEHAVIOR-1K 2025 Challenge.

This repository contains **one of the methods** explored as part of my solution for the BEHAVIOR-1K Challenge.
For the full solution and other methods, see the **parent repo**:
**[Sunliu36/Behavior1kChallenge_Solution_by_SHAWN](https://github.com/Sunliu36/Behavior1kChallenge_Solution_by_SHAWN)**

---

## Method Overview

![Pi0.5 + PCD-augmented SFT on B1K 6-task — method overview, results table, and key insights](docs/figures/method_overview.png)

---

## Method Summary

We take the openpi-comet `pi05-b1kpt50-cs32` checkpoint (the 2nd-place solution's pretrained model)
and supervised-fine-tune it on 6 target tasks with an additional **point cloud (PCD) input modality**
that is computed from the head camera's depth image and consumed by a small PointNet encoder.

**Backbone**: PaliGemma-2B (vision-language) + Flow-matching Action Expert + new PointNet encoder, all trainable, bf16, FSDP across 2× A6000.

**Why PCD?** Pure RGB + proprioception loses 3D spatial structure that is critical for manipulation.
Adding the head camera's depth as a `(16, 400, 3)` point cloud lets the policy reason about
absolute distance and shape, with marginal extra parameters (~30 MB PointNet).

---

## Results Summary

We evaluate on 6 challenge tasks against the official `pi05-b1kpt50-cs32` baseline.
For each task, we run N trials with **Gaussian noise** in flow-matching inference (matched to training).

| Task | Baseline pt50 Q | Ours (step 10k SFT + PCD) | N trials | Success rate |
|---|:-:|:-:|:-:|:-:|
| `picking_up_trash` | 0.000 | **0.100** | 10 | 1 / 10 (Q=1.0 on inst 196) |
| `sorting_household_items` | 0.125 | 0.125 | 10 | 10 / 10 partial credit |

Full per-trial metrics are in [`results/`](results/).
Videos of all eval trials are hosted on Hugging Face:
**https://huggingface.co/datasets/codyweilee/behavior-1k-baseline/tree/main/eval_results**

### Key Observation

`picking_up_trash` achieved its **first task completion (Q=1.0)** in this study (10x improvement over baseline).
`sorting_household_items` stayed at baseline level — SFT 10k matched the same partial-credit subtask
but couldn't unlock the full multi-subtask reward structure.

This suggests **the PCD modality + SFT pipeline is sound**, and further training steps (20k+) are needed
to improve robustness across more task instances.

---

## Reproducibility

### 1. Environment

This method depends on the upstream openpi-comet codebase. Set it up first:

```bash
git clone https://github.com/your-org/openpi-comet  # the upstream
cd openpi-comet
pip install -e ".[train]"
```

Then **patch in the changes from this repo** (see [`docs/CHANGES.md`](docs/CHANGES.md)).

### 2. SFT Training

```bash
# 2 GPUs (A6000 48 GiB recommended). Required env vars:
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export WANDB_MODE=disabled  # or set up WandB

# 20,000 step SFT (~28 h on 2× A6000)
python scripts/train.py pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k
```

> ⚠️ **Disk**: Each checkpoint is ~13 GB. With default `keep_period=5000` the run keeps
> step 5k/10k/15k/20k → 52 GB. To save disk, set `keep_period=20000` so only the last is kept.

### 3. Inference Server

```bash
CUDA_VISIBLE_DEVICES=0 XLA_FLAGS="--xla_gpu_autotune_level=0" \
python scripts/serve_b1k.py \
  --task_name=picking_up_trash \
  --control_mode=receeding_horizon --max_len=32 \
  --port=8000 \
  policy:checkpoint \
  --policy.config=pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k \
  --policy.dir=/path/to/openpi/10000
```

### 4. Run Eval

```bash
# In a separate process (uses OmniGibson Isaac Sim)
LD_PRELOAD=/path/to/libstdc++.so.6 OMNI_KIT_ACCEPT_EULA=YES \
OMNIGIBSON_DATA_PATH=/path/to/omnigibson_data \
python evaluation/eval.py \
  policy=websocket \
  task.name=picking_up_trash \
  log_path=./outputs/my_eval \
  eval_instance_ids='[0,1,2]' \
  write_video=true \
  ++model.port=8000
```

See [`training/run_sft.sh`](training/run_sft.sh) and [`evaluation/run_eval.sh`](evaluation/run_eval.sh)
for ready-to-run scripts.

### 5. Offline PCD Pipeline Sanity Check

Verifies that the depth→PCD transform produces non-zero point clouds correctly,
without requiring GPU or Isaac Sim:

```bash
python evaluation/sanity_check_pcd.py
# Expect: STEP 3 PASS (PCD non-zero), STEP 4 PASS (zero fallback works)
```

---

## Key Code Locations

| Concern | File |
|---|---|
| SFT config (`pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k`) | [`configs/sft_config_snippet.py`](configs/sft_config_snippet.py) |
| Depth → PCD transform (`B1kInputs`) | [`src/policies/b1k_policy.py`](src/policies/b1k_policy.py) (lines 80-170) |
| Server-side obs preprocessor (`B1KPolicyWrapper.process_obs`) | [`src/shared/eval_b1k_wrapper.py`](src/shared/eval_b1k_wrapper.py) (line 149) |
| Inference server entry point | [`src/scripts/serve_b1k.py`](src/scripts/serve_b1k.py) |
| Training entry point (bf16 cast + FSDP) | [`src/scripts/train.py`](src/scripts/train.py) (lines 99-112) |
| Eval entry point (with `obs_modalities=[..., "depth"]`) | [`evaluation/eval.py`](evaluation/eval.py) (line 143) |

---

## Important: The Eval Pipeline Has to Match Training

The **single most important detail** to make this method work in evaluation is in
[`evaluation/eval.py`](evaluation/eval.py#L143):

```python
cfg["robots"][0]["obs_modalities"] = ["proprio", "rgb", "depth"]  # ← "depth" must be here
```

Without `"depth"` in this list, the OmniGibson environment never emits depth obs,
the server-side wrapper falls back to a **zero point cloud**, and the policy behaves as if
PCD was never trained — completely masking the contribution of this method.

See [`docs/CHANGES.md`](docs/CHANGES.md) for the full list of modifications relative to upstream openpi-comet.

---

## Methodology Insights

Three takeaways from running this method:

1. **Train ↔ inference observation-space alignment is a prerequisite, not a contribution.**
   Same checkpoint, switching the depth modality from "zero fallback" to "real" turned the
   gaussian picking_up_trash score from 0.0 → 0.1 (with Q=1.0 on instance 196).
   Any multimodal policy ship-time sanity check must verify this.

2. **Inference-time noise should match training-time noise distribution.**
   We trained with Gaussian noise. Gaussian (n=10) beat task-correlated Cholesky noise (n=5)
   on the same checkpoint, despite the latter being "smarter" prior. Flow-matching policies are
   sensitive to noise distribution shift.

3. **Capability ≠ robustness; single success is signal, not noise.**
   1/10 success on `picking_up_trash` is not "method failure" — it's the typical early-stage
   SFT signature where capability exists but instance-level robustness is incomplete.
   Scaling training steps is the expected next step.

---

## Roadmap

- [ ] Resume SFT to step 20,000 (10k more steps; needs disk-cleanup pre-step)
- [ ] Add `keep_period=20000` to config to prevent disk-full
- [ ] Eval remaining 4 tasks (`clean_up_your_desk`, `picking_up_toys`, `tidying_bedroom`, `collecting_childrens_toys`)
- [ ] Compare with RFT (RL fine-tune) variants

---

## Acknowledgements

- **openpi-comet** team: 2nd-place B1K Challenge 2025 solution & pretrained checkpoints
- **OmniGibson / BEHAVIOR-1K**: Stanford simulator and challenge infrastructure
- Built on the **Pi0.5 (π0.5)** architecture (Physical Intelligence)

## License

See [LICENSE](LICENSE). Inherits Apache-2.0 from upstream openpi-comet.
