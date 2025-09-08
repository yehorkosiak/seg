"""
SegmentationPH - YOLOE Integration Package

A comprehensive package for object detection and segmentation visualization
using the YOLOE (You Only Look Once - Everything) model.
"""

from .yoloe_detector import YOLOEDetector
from .visualizer import Visualizer

__version__ = "0.1.0"
__all__ = ["YOLOEDetector", "Visualizer"]