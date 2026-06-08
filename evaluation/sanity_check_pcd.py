#!/usr/bin/env python3
"""
Offline sanity check for the PCD inference pipeline.

不依賴 server / GPU / Isaac Sim，純粹驗證：
1. wrapper.transform_obs 對 zed_link::depth_linear key 的處理
2. B1kInputs(depth_as_pcd=True) 的 PCD 輸出非零、shape 對

不會干擾正在跑的 picking_up_trash eval。
"""
import sys
import numpy as np

sys.path.insert(0, "/extra_home2/shawn/DESKTOP/B1k/openpi-comet/src")
sys.path.insert(0, "/extra_home2/shawn/DESKTOP/B1k/openpi-comet/packages/openpi-client/src")

print("=" * 70)
print("PCD Pipeline Sanity Check (offline, no GPU)")
print("=" * 70)

# === STEP 1: 模擬 client 送過來的 obs（含 zed_link depth_linear，模擬 eval.py:143 啟用 depth 後的狀況）===
print("\n[STEP 1] 模擬 client 送到 server 的 obs (含 depth_linear key)")
fake_depth = np.random.uniform(0.5, 5.0, size=(720, 720)).astype(np.float32)  # 模擬一張 720×720 depth
fake_rgb = np.random.randint(0, 255, size=(720, 720, 3), dtype=np.uint8)

obs_from_client = {
    "robot_r1::robot_r1:zed_link:Camera:0::rgb": fake_rgb,
    "robot_r1::robot_r1:left_realsense_link:Camera:0::rgb": fake_rgb,
    "robot_r1::robot_r1:right_realsense_link:Camera:0::rgb": fake_rgb,
    "robot_r1::robot_r1:zed_link:Camera:0::depth_linear": fake_depth,
    "robot_r1::proprio": np.random.randn(23).astype(np.float32),
    "robot_r1::cam_rel_poses": np.random.randn(21).astype(np.float32),
    "task_id": np.array([21], dtype=np.int64),  # picking_up_trash
}
print(f"  obs key count: {len(obs_from_client)}")
print(f"  depth_linear shape: {obs_from_client['robot_r1::robot_r1:zed_link:Camera:0::depth_linear'].shape}")
print(f"  depth_linear range: [{fake_depth.min():.3f}, {fake_depth.max():.3f}]")

# === STEP 2: 跑 B1KPolicyWrapper.transform_obs（用 fake policy） ===
print("\n[STEP 2] 模擬 wrapper.transform_obs 處理")
from openpi.shared.eval_b1k_wrapper import B1KPolicyWrapper


class FakePolicy:
    metadata = {}
    def infer(self, *_args, **_kw):
        return {"actions": np.zeros((32, 32))}


wrapper = B1KPolicyWrapper(
    FakePolicy(),
    task_name="picking_up_trash",
    control_mode="receeding_horizon",
    max_len=32,
    action_horizon=5,
    temporal_ensemble_max=3,
    fine_grained_level=0,
    correlated_noise_path=None,
)

# transform_obs 是 wrapper 私有方法，名稱可能不一樣 - 看實際結構
import inspect
methods = [m for m in dir(wrapper) if not m.startswith('_') and callable(getattr(wrapper, m))]
print(f"  wrapper public methods: {methods}")

# 在 wrapper 內部找 transform_obs
for name in ['transform_obs', '_transform_obs', 'process_obs', '_process_obs']:
    if hasattr(wrapper, name):
        print(f"  Found transform fn: {name}")
        fn = getattr(wrapper, name)
        try:
            processed = fn(obs_from_client)
            print(f"  processed_obs keys: {list(processed.keys())}")
            has_depth = "observation/egocentric_depth" in processed
            print(f"  has 'observation/egocentric_depth'? {has_depth}")
            if has_depth:
                d = processed["observation/egocentric_depth"]
                print(f"    shape: {d.shape}, range: [{d.min():.3f}, {d.max():.3f}], nonzero: {np.count_nonzero(d)}")
        except Exception as e:
            print(f"  ERROR calling {name}: {e}")
        break

# === STEP 3: 跑 B1kInputs(depth_as_pcd=True) 看 PCD ===
print("\n[STEP 3] 跑 B1kInputs(depth_as_pcd=True, pcd_downsample=9) 驗證 PCD 非零")
from openpi.policies.b1k_policy import B1kInputs

inputs = B1kInputs(action_dim=32, depth_as_pcd=True, pcd_downsample=9)

# B1kInputs 期待的 input data dict（從 b1k_policy.py 的 __call__ 看）
data_for_b1k = {
    "observation/state": np.random.randn(23).astype(np.float32),
    "observation/egocentric_camera": fake_rgb,
    "observation/wrist_image_left": fake_rgb,
    "observation/wrist_image_right": fake_rgb,
    "observation/egocentric_depth": fake_depth,  # ← 關鍵
    "prompt": "test prompt",
}

try:
    out = inputs(data_for_b1k)
    print(f"  output keys: {list(out.keys())}")
    if "pcd_xyz" in out:
        pcd = out["pcd_xyz"]
        print(f"  pcd_xyz shape: {pcd.shape}")
        print(f"  pcd_xyz range: [{pcd.min():.3f}, {pcd.max():.3f}]")
        nz = np.count_nonzero(pcd)
        print(f"  pcd_xyz nonzero count: {nz} / {pcd.size} ({100*nz/pcd.size:.1f}%)")
        if nz > 0:
            print("  ✓ PASS: PCD is NON-ZERO when depth is provided")
        else:
            print("  ✗ FAIL: PCD is all zero even with depth provided")
    else:
        print("  ✗ FAIL: 'pcd_xyz' missing from output")
except Exception as e:
    import traceback
    print(f"  ERROR: {e}")
    traceback.print_exc()

# === STEP 4: 驗證 fallback path：不給 depth 時是否回零 PCD ===
print("\n[STEP 4] 驗證 fallback：不給 depth 時")
data_no_depth = {k: v for k, v in data_for_b1k.items() if k != "observation/egocentric_depth"}
try:
    out = inputs(data_no_depth)
    if "pcd_xyz" in out:
        pcd = out["pcd_xyz"]
        nz = np.count_nonzero(pcd)
        print(f"  pcd_xyz shape: {pcd.shape}, nonzero: {nz} / {pcd.size}")
        if nz == 0:
            print("  ✓ PASS: PCD is ZERO when depth missing (fallback works)")
        else:
            print(f"  ✗ UNEXPECTED: fallback should be all-zero but got {nz} nonzero")
    else:
        print("  ✗ FAIL: 'pcd_xyz' missing from output")
except Exception as e:
    print(f"  ERROR: {e}")

print("\n" + "=" * 70)
print("結論")
print("=" * 70)
print("如果 STEP 3 PASS + STEP 4 PASS：")
print("  → wrapper + b1k_policy transform 邏輯是正確的")
print("  → inference 時 PCD 非零的唯一前提是：client 真的有送 depth_linear key")
print("  → 這由 eval.py:143 的 obs_modalities=['proprio','rgb','depth'] 決定")
print("  → 已確認 eval.py:143 ✓ → 整條 pipeline 應該健康")
print("\n要 100% 證實 inference 時真的非零，需要在 wrapper.transform_obs 加 print")
print("並 restart server——這只能等 picking_up_trash 完成後做。")
