from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class K4TrainingError(ValueError):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail

    def __str__(self) -> str:
        return self.detail


def _weights(value, size: int) -> NDArray[np.float64]:
    weights = np.asarray(value)
    if weights.dtype.kind not in 'iuf' or weights.shape != (size,):
        raise K4TrainingError('Reliability must be a real vector aligned with predictions')
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise K4TrainingError('Reliability must lie in [0, 1] without clipping')
    return np.array(weights, dtype=np.float64, copy=True)


def build_k4_pseudo_info(prediction, thresholds):
    boxes = np.asarray(prediction['pred_boxes'])
    labels = np.asarray(prediction['pred_labels'])
    scores = np.asarray(prediction['pred_scores'])
    if boxes.ndim != 2 or boxes.shape[1] not in (7, 9):
        raise K4TrainingError('Detector boxes must have seven geometry or nine geometry/velocity columns')
    size = len(boxes)
    velocity_xy = (np.array(boxes[:, 7:9], dtype=np.float64, copy=True)
                   if boxes.shape[1] == 9 else np.zeros((size, 2), dtype=np.float64))
    reliability = _weights(prediction.get('spcra_reliability'), size)
    accepted = np.asarray(prediction.get('spcra_k4_accepted'))
    if accepted.dtype.kind != 'b' or accepted.shape != (size,):
        raise K4TrainingError('K4 acceptance must be an aligned boolean sidecar')
    if labels.shape != (size,) or scores.shape != (size,):
        raise K4TrainingError('Prediction labels/scores must align with boxes')
    if not np.isfinite(labels).all() or np.any((labels < 1) | (labels > 10) | (labels != np.floor(labels))):
        raise K4TrainingError('Prediction labels must remain one-based classes 1..10')
    negative = np.asarray(thresholds.get('NEG_THRESH', [0.]*10), dtype=np.float64)
    positive = np.asarray(thresholds['SCORE_THRESH'], dtype=np.float64)
    if negative.shape != (10,) or positive.shape != (10,):
        raise K4TrainingError('Pseudo thresholds must have ten class entries')
    valid = (np.isfinite(boxes[:, :7]).all(axis=1) & np.isfinite(velocity_xy).all(axis=1)
             & (boxes[:, 3:6] > 0).all(axis=1)
             & np.isfinite(scores) & (scores >= 0) & (scores <= 1))
    classes = labels.astype(np.int64) - 1
    keep = valid & ((scores >= negative[classes]) | accepted)
    signed = np.where(accepted, labels, -labels)
    gt_boxes = np.column_stack((boxes[keep, :7], signed[keep], scores[keep]))
    return {'gt_boxes': gt_boxes, 'reliability_weights': reliability[keep],
            'velocity_xy': velocity_xy[keep]}
