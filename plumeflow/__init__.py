"""plumeflow - optical-flow analysis of volcanic plume video.

Quick start:
    from plumeflow import AnalysisConfig, analyze
    cfg = AnalysisConfig(roi=(110, 14, 300, 150))
    result = analyze("video.mp4", cfg, out_dir="results")
    print(result.summary)

All motion is apparent image motion (pixels) unless a Calibration is given.
"""
from .calibration import Calibrator
from .config import (AnalysisConfig, Calibration, DetectionConfig, FarnebackParams,
                     LucasKanadeParams, TrackingConfig)
from .detection import ColourModelAshDetector, HeuristicAshDetector, PresenceGate
from .evaluation import (evaluate_against_labels, export_sample_frames, kymographs,
                         score_presence)
from .flow import angular_error, circular_mean_deg, direction_jitter, image_angle_deg
from .pipeline import AnalysisResult, analyze
from .tracking import PlumeTracker
from .video import get_frame, preview_with_grid, read_video_info

__version__ = "1.0.0"
__all__ = [n for n in dir() if not n.startswith("_")]
