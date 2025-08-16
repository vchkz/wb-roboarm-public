import numpy as np
import cv2
from typing import List, Dict, Any
from scipy.interpolate import splprep, splev


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    if mask1.shape != mask2.shape:
        raise ValueError("Masks must have the same shape for IoU calculation.")
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection) / union


class FusionEngine:
    def __init__(self, config: Dict[str, Any]):
        self.iou_threshold = config.get('iou_threshold', 0.8)
        self.gradient_threshold = config.get('gradient_threshold', 50)
        self.spline_smoothing_factor = config.get('spline_smoothing_factor', 500)
        self.spline_num_points = config.get('spline_num_points', 200)

    def fuse(
            self,
            nn_predictions: List[Dict[str, Any]],
            classical_gradient_masks: np.ndarray
    ) -> List[Dict[str, Any]]:
        final_detections: List[Dict[str, Any]] = []

        for pred in nn_predictions:
            orig_mask = pred['mask'].astype(bool)

            x1, y1, x2, y2 = map(int, pred['bbox'])

            h, w = classical_gradient_masks.shape
            x1c, x2c = max(0, min(w, x1)), max(0, min(w, x2))
            y1c, y2c = max(0, min(h, y1)), max(0, min(h, y2))

            grad_crop = classical_gradient_masks[y1c:y2c, x1c:x2c].astype(np.float32)
            mask_crop = orig_mask[y1c:y2c, x1c:x2c]

            edge_mask = grad_crop > self.gradient_threshold
            refined_crop = mask_crop.copy()
            refined_crop[edge_mask] = False

            spline_rasterized_crop = np.zeros_like(refined_crop, dtype=np.uint8)
            mask_for_contours = refined_crop.astype(np.uint8)
            contours, _ = cv2.findContours(mask_for_contours, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if largest_contour.shape[0] > 5:
                    try:
                        x = largest_contour[:, 0, 0]
                        y = largest_contour[:, 0, 1]

                        tck, u = splprep([x, y], s=self.spline_smoothing_factor, per=True)
                        u_new = np.linspace(u.min(), u.max(), self.spline_num_points)
                        x_new, y_new = splev(u_new, tck, der=0)

                        new_contour_points = np.c_[x_new, y_new].astype(np.int32)
                        cv2.fillPoly(spline_rasterized_crop, [new_contour_points], 1)
                    except Exception:
                        spline_rasterized_crop = refined_crop.astype(np.uint8)
                else:
                    spline_rasterized_crop = refined_crop.astype(np.uint8)

            final_refined_crop = spline_rasterized_crop.astype(bool)

            refined_mask = orig_mask.copy()
            refined_mask[y1c:y2c, x1c:x2c] = final_refined_crop

            iou = compute_iou(orig_mask, refined_mask)
            if iou >= self.iou_threshold:
                pred['mask'] = (refined_mask.astype(np.uint8) * 255)
            else:
                pred['mask'] = (orig_mask.astype(np.uint8) * 255)

            final_detections.append(pred)

        return final_detections