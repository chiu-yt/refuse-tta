import numpy as np


def apply_rg_plm(boxes, reliability, *, mode='reweight', min_reliability=0.35,
                 score_blend=0.5, score_caps=None, cap_threshold=0.35):
    """Return selected [box7, signed class, score] rows and their source mask.

    score_caps maps positive, one-based class IDs to score ceilings.
    """
    boxes = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] != 9:
        raise ValueError('Expected an (N, 9) pseudo-label array')
    if mode not in ('filter', 'reweight'):
        raise ValueError('Expected filter or reweight')
    if reliability is None:
        reliability = np.ones(len(boxes), dtype=np.float32)
    weights = np.asarray(reliability, dtype=np.float32)
    if weights.shape != (len(boxes),):
        raise ValueError('Reliability must align with pseudo-label rows')
    valid = np.isfinite(boxes).all(axis=1) & np.isfinite(weights)
    weights = np.clip(weights, 0., 1.)
    keep = valid & (weights >= min_reliability) if mode == 'filter' else valid
    selected = boxes[keep].astype(np.result_type(boxes.dtype, np.float32), copy=False)
    retained = weights[keep]
    if mode == 'reweight':
        blend = float(np.clip(score_blend, 0., 1.))
        selected[:, 8] *= (1. - blend) + blend * retained

    for class_id, ceiling in (score_caps or {}).items():
        if np.isfinite(ceiling):
            capped = (np.abs(selected[:, 7]) == class_id) & (retained < cap_threshold)
            selected[capped, 8] = np.minimum(selected[capped, 8], ceiling)
    return selected, keep
