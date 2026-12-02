import math

import numpy as np
from scipy.signal import find_peaks

# 360 unit vectors on the x-y plane, one per 1-degree azimuth bin (same as apkit.load_pts_horizontal)
_aindex = np.arange(360) * 2 * np.pi / 360
PTS_HORIZONTAL = np.array([np.cos(_aindex), np.sin(_aindex), np.zeros(360)]).T


def azimuth_distance(a, b):
    """Angle (rad) between the x-y projections of a and b (same as apkit.azimuth_distance)."""
    a, b = a[:2], b[:2]
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-16:
        return math.pi
    sim = np.dot(a, b) / denom
    if sim > 1.0:
        return 0.0
    elif sim < -1.0:
        return math.pi
    return math.acos(sim)


class evaluation_DOA:
    """DoA metrics from 360-bin azimuth likelihoods.

    MAE / ACC: the top-N peaks (N = number of GT sources) are matched to the nearest GT.
    Precision / Recall: peaks above pred_threshold count as detections, TP if within doa_threshold.
    """

    def __init__(self, doa_threshold=5, pred_threshold=0.45):
        self._spatial_T = doa_threshold * np.pi / 180
        self._pred_T = pred_threshold

        self._num_all_pred = 0
        self._num_all_gts = 0
        self._num_all_peaks = 0
        self._num_correct_pred = 0
        self._TP = 0
        self._total_DE = 0

    def compute_scores(self):
        MAE = math.pi / 2. if self._num_all_peaks <= 0. else self._total_DE / self._num_all_peaks
        ACC = 0. if self._num_all_peaks <= 0. else self._num_correct_pred / self._num_all_peaks
        Precision = 0. if self._num_all_pred <= 0. else self._TP / self._num_all_pred
        Recall = 0. if self._num_all_gts <= 0. else self._TP / self._num_all_gts
        return MAE * 180 / math.pi, ACC, Precision, Recall

    def _min_dist_to_gt(self, pred_doa_idx, gt_doas_fr, num_of_gt_ref):
        return min(abs(azimuth_distance(PTS_HORIZONTAL[pred_doa_idx], gt_doas_fr[i * 3:(i + 1) * 3]))
                   for i in range(num_of_gt_ref))

    def update_scores(self, num_fr, num_of_gts, gt_doas, pred):
        for idx_fr in range(num_fr):
            peak_indice = find_peaks(pred[idx_fr])
            peak_list = np.array([peak_indice[0], pred[idx_fr, peak_indice[0]]]).transpose().tolist()
            peak_list = sorted(peak_list, key=lambda peak: peak[1], reverse=True)
            peak_list_th = [p for p in peak_list if self._pred_T < p[1]]

            num_of_gt_ref = int(num_of_gts[idx_fr])
            num_of_gt_pred_th = len(peak_list_th)

            # Unknown number of sources: precision & recall
            self._num_all_gts += num_of_gt_ref
            self._num_all_pred += num_of_gt_pred_th
            for idx_gt_pred in range(min(num_of_gt_pred_th, num_of_gt_ref)):
                min_angle_dist = self._min_dist_to_gt(int(peak_list_th[idx_gt_pred][0]), gt_doas[idx_fr], num_of_gt_ref)
                if min_angle_dist < self._spatial_T:
                    self._TP += 1

            # Known number of sources: MAE & ACC
            if len(peak_list) > 0:
                for idx_gt_pred in range(num_of_gt_ref):
                    min_angle_dist = self._min_dist_to_gt(int(peak_list[idx_gt_pred][0]), gt_doas[idx_fr], num_of_gt_ref)
                    self._total_DE += min_angle_dist
                    self._num_all_peaks += 1
                    if min_angle_dist < self._spatial_T:
                        self._num_correct_pred += 1
