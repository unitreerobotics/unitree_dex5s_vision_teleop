"""Select the nearest confidence-qualified wrist independently for each side."""

import torch


def select_nearest_hands(joints, translations, sides, confidence, threshold):
    """Return candidate indices (left, right), using raw camera-space distance.

    Joints have canonical right-hand axes; translations have physical camera
    axes. Reject invalid skeletons/cameras and wrists behind the camera. Ties
    in distance prefer higher detector confidence. No EMA state is consulted.
    """
    wrists = joints[:, 0].float().clone()
    wrists[:, 0] *= 2 * (sides > 0.5).float() - 1
    wrists += translations.float()
    distances = torch.linalg.vector_norm(wrists, dim=1)
    valid = (torch.isfinite(joints).all(dim=(1, 2))
             & torch.isfinite(translations).all(dim=1)
             & torch.isfinite(sides) & torch.isfinite(confidence)
             & torch.isfinite(distances) & (confidence > threshold)
             & (wrists[:, 2] > 0))
    selected = []
    for right in (False, True):
        ids = torch.nonzero(valid & ((sides > 0.5) == right)).flatten().tolist()
        if ids:
            selected.append(min(ids, key=lambda i: (float(distances[i]), -float(confidence[i]))))
    return selected
