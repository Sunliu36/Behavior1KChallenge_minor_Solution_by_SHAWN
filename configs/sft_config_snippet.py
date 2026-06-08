    # Note: comet-1.5k dropped — requires video files (~100GB) not downloaded
    TrainConfig(
        name="pi05_b1k-6task_sft_gauss_lr2.5e-6_step20k",
        exp_name="openpi",
        project_name="B1K",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=32, pcd=True),
        data=LeRobotB1KRGBDDataConfig(
            repo_id="behavior-1k/2025-challenge-demos",
            assets=AssetsConfig(
                assets_dir="/extra_home2/shawn/DESKTOP/B1k/openpi-comet/checkpoints/openpi_comet/pi05-b1kpt50-cs32/assets",
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                episodes_index=list(range(200)),
                behavior_dataset_root="/media/public_dataset2/behavior-1k/2025-challenge-demos",
                tasks=[
                    "sorting_household_items",
                    "clean_up_your_desk",
                    "picking_up_trash",
                    "picking_up_toys",
                    "tidying_bedroom",
                    "collecting_childrens_toys",
                ],
                fine_grained_level=0,
                modalities=["rgb", "depth"],
            ),
            depth_as_pcd=True,
            pcd_downsample=9,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/extra_home2/shawn/DESKTOP/B1k/openpi-comet/checkpoints/openpi_comet/pi05-b1kpt50-cs32/params"
        ),
        num_train_steps=20_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            peak_lr=2.5e-6,
            decay_steps=20_000,
        ),
        freeze_filter=pi0_config.Pi0Config(pi05=True, action_horizon=32, pcd=True).get_freeze_filter(),
        ema_decay=None,
        checkpoint_base_dir=".",
        num_workers=4,
        batch_size=4,  # 2 GPUs × 2 per device (memory constrained)
    ),
    # 3. RFT Configs
    TrainConfig(
        name="pi05_b1k-turning_on_radio_lr2.5e-6_step20k_rft",
        exp_name="openpi",
