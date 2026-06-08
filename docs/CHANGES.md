# Changes Relative to Upstream openpi-comet

This repository extracts and modifies a subset of files from the
[openpi-comet](https://github.com/Physical-Intelligence/openpi) codebase to enable
the **PCD-augmented Pi0.5 SFT** method on BEHAVIOR-1K.

When integrating with upstream, apply these changes:

## Code Changes

### 1. `src/openpi/training/data_loader.py`
- Add `check_timestamp_sync=False` to the LeRobot dataset config.
- Reason: B1K demos can have sub-millisecond timestamp drift between cameras; the strict
  check fails false-positive and blocks training. Inference is unaffected.

### 2. `src/openpi/policies/b1k_policy.py`
- Add `depth_to_pcd(depth_image, intrinsics, downsample)` function (line 80).
- Add `depth_as_pcd: bool = False` and `pcd_downsample: int = 6` fields to `B1kInputs`.
- In `B1kInputs.__call__`:
  - If `depth_as_pcd=True` and `observation/egocentric_depth` is present,
    convert depth → point cloud `(16, 400, 3)` via `depth_to_pcd`.
  - Otherwise fall back to zero PCD (shape preserved).
  - Add `pcd_xyz` to the output dict.

### 3. `src/openpi/shared/eval_b1k_wrapper.py`
- In `B1KPolicyWrapper.process_obs` (line 149):
  - Check for `robot_r1::robot_r1:zed_link:Camera:0::depth_linear` in the incoming obs.
  - If present, resize to fixed size and write to `observation/egocentric_depth`.

### 4. `src/openpi/training/config.py`
- Add a new `TrainConfig` named `pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k`:
  - `model=Pi0Config(pi05=True, action_horizon=32, pcd=True)`
  - `data=LeRobotB1KRGBDDataConfig(..., depth_as_pcd=True, pcd_downsample=9)`
  - `weight_loader=CheckpointWeightLoader("/path/to/pi05-b1kpt50-cs32/params")`
  - 6 tasks × 200 episodes, gaussian noise, LR 2.5e-6 cosine, 20k steps,
    batch_size=4 (2 GPU × 2 per device).
- See [`configs/sft_config_snippet.py`](../configs/sft_config_snippet.py) for the full snippet.

### 5. `scripts/train.py`
- Cast all params (frozen + trainable) to bf16 before optimizer init (lines 99-112).
- This saves ~6.75 GiB by training the Action Expert in bf16 (instead of fp32 master copy).
- Required to fit the model on 2× A6000 48 GiB with FSDP.

### 6. `BEHAVIOR-1K/OmniGibson/omnigibson/learning/eval.py:143` ⭐ **most critical**
- Change:
  ```python
  # before
  cfg["robots"][0]["obs_modalities"] = ["proprio", "rgb"]
  # after
  cfg["robots"][0]["obs_modalities"] = ["proprio", "rgb", "depth"]
  ```
- Without `"depth"`, OmniGibson never emits depth observations → server falls back to
  zero PCD → all training value is invisible at eval time.

## Optional but Recommended

### `src/openpi/training/config.py` `keep_period`
- Default `keep_period=5000` keeps every 5k-step checkpoint (4 × 13 GB = 52 GB for 20k step run).
- For disk-constrained machines, set `keep_period=20000` so only the final checkpoint is kept.

## Things NOT Changed

- PaliGemma-2B weights (used as-is from pretrained `pi05-b1kpt50-cs32`)
- LoRA — this method does **full fine-tuning** (LoRA cannot inject the new PointNet encoder).
- Inference control mode (`receeding_horizon`, `max_len=32`, `action_horizon=5`) — defaults preserved.
