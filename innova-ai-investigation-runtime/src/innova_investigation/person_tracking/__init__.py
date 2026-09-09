"""Modo Person Tracking: rastreo de una persona de referencia en grabaciones.

Este paquete es autocontenido a proposito. No modifica ninguno de los flujos
que ya funcionan (busqueda de objeto, event monitor, ROI interaction search);
solo reutiliza sus piezas: el detector YOLO ya cacheado, los bridges de
descarga, el job store y el servicio de artifacts.

Ver ``docs/MODE_PERSON_TRACKING.md`` para el diseno completo.
"""

from .descriptors import (
    AppearanceEncoder,
    AppearanceSignature,
    BandedColorEncoder,
    get_encoder,
)
from .gallery import MatchScore, ReferenceGallery
from .scanner import Candidate, ScanStats, collect_tracklets, scan_clip_for_target, score_tracklets
from .tracklets import Tracklet, TrackletBuilder

__all__ = [
    "AppearanceEncoder",
    "AppearanceSignature",
    "BandedColorEncoder",
    "Candidate",
    "MatchScore",
    "ReferenceGallery",
    "ScanStats",
    "Tracklet",
    "TrackletBuilder",
    "collect_tracklets",
    "get_encoder",
    "scan_clip_for_target",
    "score_tracklets",
]
