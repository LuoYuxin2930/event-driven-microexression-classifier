# SAMM Best Route Snapshot

This repository snapshot keeps only the best SAMM route source code and result logs.
It does not include weights, raw data, or intermediate caches.

## Best Route

- Route: `event_guided_shared_box_positive_v5 + asym_focal_noise_v1`
- Scope: `SAMM-only LOSO`
- Best seed: `3407`
- Training settings: `batch_size=64`, `learning_rate=5e-5`, `epochs=100`, `device=cpu`

## Results

- `seed_3407` best: `UAR 0.8347 / ACC 0.8872 / UF1 0.8380`
- 4-seed aggregate best mean +/- std: `UAR 0.7787 +/- 0.0403 / ACC 0.8722 +/- 0.0106 / UF1 0.8089 +/- 0.0199`

## Included Code

- `code/best_route_v5/event_guided_htnet_preprocess.py`
- `code/best_route_v5/prepare_samm_event_guided_split.py`
- `code/best_route_v5/train_samm_event_guided_htnet.py`
- `code/best_route_v5/event_guided_shared_box_surprise_v1.py`
- `code/best_route_v5/event_guided_shared_box_surprise_v2.py`
- `code/best_route_v5/event_guided_shared_box_positive_v5.py`
- `code/best_route_v5/train_samm_event_guided_htnet_asym_focal_noise_v1.py`
- `code/best_route_v5/run_stage0_seed_sweep.py`
- `code/best_route_v5/event_guided_htnet_preprocess_refined_au.py`
- `code/best_route_v5/run_samm_event_guided_experiment.py`
- `code/best_route_v5/aggregate_samm_event_guided_results.py`

## Included Logs

- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/aggregate_best_stage0.md`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/aggregate_best_stage0.csv`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/aggregate_best_stage0.json`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/seed_3407/train.log`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/seed_3407/metrics_best.json`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/seed_3407/metrics_final.json`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/seed_3407/predictions.csv`
- `logs/best_route_v5/samm_event_guided_shared_box_positive_v5_asym_focal_noise_v1_bs64_train/seed_3407/full_results.json`
- Other seed outputs: `train.log`, `metrics_best.json`, `metrics_final.json`, `predictions.csv`, and `full_results.json`

## Notes

- These scripts still reference the local workspace layout used during reproduction.
- This is a deliberate reproduction snapshot for the best route only.
- No weights, raw data, or other intermediate artifacts are included.
