"""Image-area-based road damage severity estimation.

Severity is assigned as Minor, Moderate, or Severe using the ratio of
the predicted segmentation mask area to the total image area.

Important limitation:
This is a 2D image-area estimate (affected pixel fraction), NOT a verified
physical measurement of pothole depth or crack width in centimetres.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend import config


@dataclass(frozen=True)
class SeverityThresholds:
    """Configurable mask-area ratio thresholds for severity classification."""

    minor_max_ratio: float = config.SEVERITY_MINOR_MAX_RATIO
    moderate_max_ratio: float = config.SEVERITY_MODERATE_MAX_RATIO

    def __post_init__(self) -> None:
        if not (0.0 < self.minor_max_ratio < self.moderate_max_ratio < 1.0):
            raise ValueError(
                "Thresholds must satisfy 0 < minor_max_ratio < moderate_max_ratio < 1"
            )


SEVERITY_ORDER = {"minor": 1, "moderate": 2, "severe": 3}
SEVERITY_NOTE = (
    "Severity is estimated from 2D segmentation mask area relative to total image area; "
    "it is not a verified physical measurement of pothole depth."
)


def classify_severity(
    mask_area_px: int | float,
    image_area_px: int | float,
    thresholds: SeverityThresholds | None = None,
) -> dict:
    """Classify damage severity from segmentation mask area and image area.

    Args:
        mask_area_px: Number of pixels inside the predicted segmentation mask.
        image_area_px: Total pixels in the image (width * height).
        thresholds: Optional custom thresholds; defaults to backend.config values.

    Returns:
        Dictionary with `severity` ('minor' | 'moderate' | 'severe'),
        `mask_area_ratio` (float), and `estimation_note` (str).
    """
    cfg = thresholds or SeverityThresholds()
    if image_area_px <= 0:
        raise ValueError("image_area_px must be positive")

    ratio = max(0.0, min(1.0, float(mask_area_px) / float(image_area_px)))

    if ratio < cfg.minor_max_ratio:
        level = "minor"
    elif ratio < cfg.moderate_max_ratio:
        level = "moderate"
    else:
        level = "severe"

    return {
        "severity": level,
        "mask_area_ratio": round(ratio, 6),
        "estimation_note": SEVERITY_NOTE,
    }


def highest_severity(severities: list[str]) -> str:
    """Return the highest severity among a list of severity labels."""
    if not severities:
        return "minor"
    return max(severities, key=lambda s: SEVERITY_ORDER.get(s.lower(), 0)).lower()
