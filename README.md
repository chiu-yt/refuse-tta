# ReFuse-TTA

Core components for test-time adaptation of camera–LiDAR 3D detectors under sparse LiDAR observations.

This is a **partial research release**. It contains the algorithms below, without a detector, data loaders, training loop, evaluation pipeline, experiment configurations or checkpoints. The defaults are API defaults, not a recipe for reproducing reported metrics.

## Components

| Module | Inputs | Output |
| --- | --- | --- |
| [SPCRA](refuse_tta/spcra) | Reference detections and four perturbed views | Per-instance reliability, match indices and view diagnostics |
| [RG-PLM](refuse_tta/rg_plm) | Predictions, acceptance decisions and reliability | Sample-local pseudo-label records or adjusted scores |
| [SG-DFA](refuse_tta/sg_dfa) | Fused and modality-specific BEV features, density and proposals | Adapted BEV features |

### SPCRA

`ViewSampler` returns point indices from Bernoulli dropout and an optional composed world transform. The caller applies the transform and supplies predictions. Boxes use `[x, y, z, dx, dy, dz, yaw]`; labels are one-based (1–10). Supply `lidar_aug_matrix` for predictions in transformed coordinates.

`compute_k4_reliability` processes references in descending confidence order. Each reference takes the nearest available same-class detection within the distance limit. Match quality decays exponentially with center distance, relative size error and score difference. Unmatched views contribute zero to the four-view mean.

### RG-PLM

The release exposes two **alternative** paths:

- `build_k4_pseudo_info` takes `pred_boxes`, `pred_labels`, `pred_scores`, `spcra_reliability` and a caller-provided Boolean `spcra_k4_accepted` vector. `SCORE_THRESH` and `NEG_THRESH` are ten-class vectors. The caller decides acceptance; the negative threshold controls which additional rows are retained with negative class IDs. Reliability and velocity remain aligned with each row.
- `apply_rg_plm` operates on `[box7, signed class, score]` rows. It either scales scores by `(1 - blend) + blend * reliability` or filters by a reliability threshold. Optional low-reliability caps use class IDs. Use the returned mask to select aligned metadata.

The K4 path does not automatically rescale pseudo-label scores.

### SG-DFA

`build_tta_density_map` bins floating-point `[batch, x, y, ...]` point rows into a normalized log-count grid. `SGDFA` combines shared BEV context with density gating and class-conditioned proposal residuals. Residual heads start at zero with a nonzero scale.

Pass a configuration dictionary with `IN_CHANNEL`, `IMAGE_CHANNEL` and `LIDAR_CHANNEL`. Enable density with `SG_DFA={"ENABLED": True}` and routing with `USE_PROPOSAL_CONTEXT=True`, `TARGET_CLASSES`, `class_names` and a six-value `point_cloud_range`.

The adapter updates `spatial_features` in the input dictionary. Optional keys are `spatial_features_img`, `spatial_features_lidar`, `tta_density_map`, `tta_proposal_boxes` (B × N × 9) and `tta_proposal_mask` (Boolean, B × N).

## Component example

Use Python 3.10+ from the repository root. Install dependencies with `python -m pip install -r requirements.txt`. Only SG-DFA requires PyTorch.

```python
import numpy as np
from refuse_tta.spcra import K4Policy, Predictions, compute_k4_reliability

reference = Predictions([[0, 0, 0, 4, 2, 1.5, 0]], [1], [0.9])
empty = Predictions(np.empty((0, 7)), [], [])
views = (reference, empty, reference, reference)
result = compute_k4_reliability(reference, views, K4Policy())
assert result.reliability[0] == 0.75
```
