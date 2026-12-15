"""
miniwasi: vectorised WASI-type bio-optical model (deep water) with a batched
Levenberg-Marquardt inversion, an ENVI image processor built on it, and a batch processor
for many images.

    from miniwasi import MiniWasi, ImageProcessor, BatchImageProcessor
"""

__version__ = "0.7.0"      # single source: pyproject.toml reads it from here

from .MiniWASI import MiniWasi
from .ImageProcessor import ImageProcessor
from .BatchImageProcessor import BatchImageProcessor

__all__ = ["MiniWasi", "ImageProcessor", "BatchImageProcessor"]
