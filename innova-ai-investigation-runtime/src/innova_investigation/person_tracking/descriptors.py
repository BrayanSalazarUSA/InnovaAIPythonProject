"""Descriptores de apariencia para rastreo de personas.

Por que existe este modulo
--------------------------
El scoring de personas que ya tiene el runtime
(``services/person_detection_service.py::_score_person_crop``) compara el crop
completo contra la referencia usando un histograma global, ORB y estructura.
Un histograma global mezcla camisa, pantalon, piel y fondo en un solo vector,
asi que "persona de camisa azul con pantalon negro" y "persona de camisa negra
con pantalon azul" salen casi identicas.

Aqui se parte el cuerpo en bandas horizontales y se describe cada banda por
separado. Eso hace que el orden vertical de los colores sea informacion, no
ruido promediado. Ademas se normaliza la iluminacion en el canal L de Lab, que
es lo que permite que el mismo sujeto sobreviva al cambio de camara.

El modulo expone una interfaz ``AppearanceEncoder``. Hoy solo hay una
implementacion clasica sin dependencias nuevas. El dia que se quiera meter un
modelo ReID (OSNet u otro) se agrega una segunda implementacion y nada mas del
pipeline cambia.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np


# Bandas corporales como fraccion de la altura del bbox.
# La cabeza pesa poco: es chica, suele estar borrosa y a esta distancia aporta
# menos que la ropa. El torso es el que manda.
BODY_BANDS: tuple[tuple[str, float, float, float], ...] = (
    # (nombre, y_inicio, y_fin, peso)
    ("head", 0.00, 0.20, 0.12),
    ("torso", 0.20, 0.58, 0.50),
    ("legs", 0.58, 1.00, 0.38),
)

# Fraccion central del ancho que se conserva. Un bbox de persona siempre trae
# fondo en las esquinas; quedarse con el centro es un recorte de fondo casi
# gratis comparado con segmentar de verdad.
CENTER_WIDTH_KEEP = 0.62

HSV_BINS = (16, 8)   # H, S
LAB_BINS = (10, 10)  # a, b
LUMA_BINS = 8        # L parcialmente normalizada

# Cuanto de la desviacion de luminosidad del recorte se compensa.
#
#   L_ajustada = L - LUMA_ALPHA * (mediana_L_del_recorte - 128)
#
# 1.0 = luminosidad totalmente relativa al recorte. Suena bien pero rompe el
# descriptor: una persona vestida toda de negro y otra toda de blanco quedan
# identicas, porque en ambas cada banda esta "a la altura de su propia mediana".
# 0.0 = luminosidad absoluta, que se desarma en cuanto una camara esta mas
# expuesta que otra.
# 0.45 salio del barrido de parametros de scripts/bench_person_tracking.py:
# compensa la mayor parte del cambio de exposicion y conserva el dato de si la
# ropa es clara u oscura.
LUMA_ALPHA = 0.45

# Peso del bloque de luminosidad dentro de cada banda, tambien del barrido.
# Por encima de ~2.6 empieza a dominar sobre el color y confunde a dos personas
# de ropa distinta pero de brillo parecido.
LUMA_WEIGHT = 2.0

MIN_CROP_SIDE = 12


@dataclass(slots=True)
class AppearanceSignature:
    """Firma de apariencia de un recorte de persona."""

    vector: np.ndarray
    """Histogramas de todas las bandas, concatenados y ya ponderados. Como cada
    bloque va L2-normalizado, comparar dos firmas es un producto punto."""

    band_lab: np.ndarray
    """Color medio en Lab por banda, shape (n_bands, 3). Se usa para el filtro
    barato que descarta la gran mayoria de candidatos antes del scoring real."""

    aspect_ratio: float
    height_px: int
    embedding: np.ndarray | None = None
    """Hueco para un vector ReID. Hoy siempre None."""

    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Utilidades internas
# --------------------------------------------------------------------------

def _gray_world(bgr: np.ndarray) -> np.ndarray:
    """Corrige el tinte de color de la camara.

    Cada NVR tiene su propio balance de blancos: la misma chaqueta sale mas
    calida en una camara y mas fria en otra. Gray-world reescala cada canal para
    que su media coincida con la media global, lo que quita el tinte sin tocar
    el orden de brillos dentro del recorte.
    """
    values = bgr.astype(np.float32)
    means = values.reshape(-1, 3).mean(axis=0) + 1e-6
    return np.clip(values * (float(means.mean()) / means), 0, 255).astype(np.uint8)


def _normalize_illumination(bgr: np.ndarray) -> np.ndarray:
    """Gray-world para el tinte, y CLAHE sobre L para el contraste local.

    El orden importa: primero se quita el tinte de la camara, despues se iguala
    el contraste. En el barrido de parametros esta combinacion supero
    claramente a cualquiera de las dos por separado.
    """
    corrected = _gray_world(bgr)
    lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_channel = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def _center_crop(region: np.ndarray) -> np.ndarray:
    """Se queda con la franja central para reducir fondo dentro del bbox."""
    height, width = region.shape[:2]
    if width < 4:
        return region
    keep = max(2, int(round(width * CENTER_WIDTH_KEEP)))
    left = (width - keep) // 2
    return region[:, left : left + keep]


BAND_VECTOR_LEN = HSV_BINS[0] * HSV_BINS[1] + LAB_BINS[0] * LAB_BINS[1] + LUMA_BINS


def _band_histogram(region_bgr: np.ndarray, *, luma_shift: float) -> np.ndarray:
    """Histograma cromatico + de luminosidad relativa de una banda.

    Tres bloques, cada uno L2-normalizado por separado:

    * **HSV(H,S)** separa bien colores saturados: una camisa roja, un chaleco
      amarillo.
    * **Lab(a,b)** se comporta mejor con tonos apagados y con cambios de
      exposicion, porque a,b no dependen de cuanta luz haya.
    * **L parcialmente normalizada** (ver ``LUMA_ALPHA``). Sin este bloque el
      descriptor no distingue negro de blanco: gris oscuro y blanco tienen
      practicamente el mismo (a,b) y la misma saturacion, asi que caerian en el
      mismo bin. Normalizarla solo a medias es lo que permite tolerar el cambio
      de exposicion sin volverse ciego a si la ropa es clara u oscura.
    """
    if region_bgr.size == 0:
        return np.zeros(BAND_VECTOR_LEN, dtype=np.float32)

    hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2LAB)

    # Ignorar pixeles casi negros para el bloque cromatico: en camaras nocturnas
    # la sombra domina el histograma y borra la senal util. El bloque de
    # luminosidad si los mira, porque ahi "es oscuro" es justamente el dato.
    value_mask = (hsv[:, :, 2] > 25).astype(np.uint8) * 255
    if int(np.count_nonzero(value_mask)) < 8:
        value_mask = None  # type: ignore[assignment]

    hsv_hist = cv2.calcHist([hsv], [0, 1], value_mask, list(HSV_BINS), [0, 180, 0, 256])
    lab_hist = cv2.calcHist([lab], [1, 2], value_mask, list(LAB_BINS), [0, 256, 0, 256])

    adjusted_l = np.clip(
        lab[:, :, 0].astype(np.int16) - int(round(luma_shift)), 0, 255
    ).astype(np.uint8)
    luma_hist = cv2.calcHist([adjusted_l], [0], None, [LUMA_BINS], [0, 256])

    parts = []
    for hist, weight in ((hsv_hist, 1.0), (lab_hist, 1.0), (luma_hist, LUMA_WEIGHT)):
        flat = hist.flatten().astype(np.float32)
        norm = float(np.linalg.norm(flat))
        parts.append((flat / norm if norm > 1e-6 else flat) * weight)
    return np.concatenate(parts)


def _band_slices(height: int) -> list[tuple[str, int, int, float]]:
    bands: list[tuple[str, int, int, float]] = []
    for name, start_ratio, end_ratio, weight in BODY_BANDS:
        y1 = int(round(height * start_ratio))
        y2 = int(round(height * end_ratio))
        if y2 - y1 < 2:
            y2 = min(height, y1 + 2)
        if y1 >= height:
            y1 = max(0, height - 2)
            y2 = height
        bands.append((name, y1, y2, weight))
    return bands


def sharpness(image: np.ndarray) -> float:
    """Varianza del Laplaciano. Sirve para preferir crops nitidos.

    Un crop movido puntua parecido a cualquier cosa, asi que elegir los frames
    nitidos de un tracklet mejora el match sin costar nada.
    """
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[0] > 96:
        scale = 96.0 / gray.shape[0]
        gray = cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------
# Interfaz de encoder
# --------------------------------------------------------------------------

@runtime_checkable
class AppearanceEncoder(Protocol):
    """Contrato que debe cumplir cualquier descriptor de apariencia.

    Meter ReID luego es implementar esto con un modelo y registrarlo en
    ``get_encoder``. El resto del pipeline no se entera.
    """

    name: str

    def encode(self, crop_bgr: np.ndarray) -> AppearanceSignature | None: ...

    def similarity(self, a: AppearanceSignature, b: AppearanceSignature) -> float: ...

    def gate_distance(self, a: AppearanceSignature, b: AppearanceSignature) -> float: ...

    def band_distances(self, a: AppearanceSignature, b: AppearanceSignature) -> np.ndarray: ...


class BandedColorEncoder:
    """Descriptor clasico por bandas. Sin dependencias fuera de OpenCV/numpy."""

    name = "banded_color_v1"

    def encode(self, crop_bgr: np.ndarray) -> AppearanceSignature | None:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        height, width = crop_bgr.shape[:2]
        if height < MIN_CROP_SIDE or width < MIN_CROP_SIDE // 2:
            return None

        # Altura fija: dos personas a distinta distancia deben producir bandas
        # comparables. El ancho se deja proporcional.
        target_h = 128
        scale = target_h / float(height)
        target_w = max(MIN_CROP_SIDE // 2, int(round(width * scale)))
        resized = cv2.resize(crop_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        normalized = _normalize_illumination(resized)

        # Desviacion de luminosidad del recorte respecto al punto medio, que se
        # compensa solo parcialmente (LUMA_ALPHA).
        full_lab = cv2.cvtColor(_center_crop(normalized), cv2.COLOR_BGR2LAB)
        luma_shift = LUMA_ALPHA * (float(np.median(full_lab[:, :, 0])) - 128.0)

        vectors: list[np.ndarray] = []
        band_lab: list[np.ndarray] = []
        for _name, y1, y2, weight in _band_slices(target_h):
            band = _center_crop(normalized[y1:y2, :])
            hist = _band_histogram(band, luma_shift=luma_shift)
            vectors.append(hist * float(weight))
            if band.size:
                lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)
                mean = lab.reshape(-1, 3).mean(axis=0).astype(np.float32)
                # Misma correccion parcial que en el histograma, para que el
                # filtro barato tampoco sea ciego a la luminosidad.
                mean[0] = mean[0] - luma_shift
                band_lab.append(mean)
            else:
                band_lab.append(np.zeros(3, dtype=np.float32))

        return AppearanceSignature(
            vector=np.concatenate(vectors).astype(np.float32),
            band_lab=np.stack(band_lab),
            aspect_ratio=float(width) / float(max(1, height)),
            height_px=int(height),
        )

    def similarity(self, a: AppearanceSignature, b: AppearanceSignature) -> float:
        """Similitud en [0, 1]. Producto punto de firmas ya normalizadas."""
        if a is None or b is None:
            return 0.0
        if a.vector.shape != b.vector.shape:
            return 0.0
        # Los bloques van L2-normalizados y ponderados; la suma de pesos al
        # cuadrado por el numero de bloques es el maximo teorico del producto
        # punto (HSV y Lab pesan 1.0, la luminancia pesa LUMA_WEIGHT).
        blocks = 1.0 + 1.0 + (LUMA_WEIGHT * LUMA_WEIGHT)
        max_dot = float(sum(w * w for _n, _s, _e, w in BODY_BANDS) * blocks)
        dot = float(np.dot(a.vector, b.vector))
        color_score = max(0.0, min(1.0, dot / max_dot if max_dot > 0 else 0.0))

        ratio = min(a.aspect_ratio, b.aspect_ratio) / max(1e-6, max(a.aspect_ratio, b.aspect_ratio))
        aspect_score = max(0.0, min(1.0, ratio))

        return round(float(0.88 * color_score + 0.12 * aspect_score), 4)

    def band_distances(self, a: AppearanceSignature, b: AppearanceSignature) -> np.ndarray:
        """Distancia Lab por banda (torso y piernas), sin promediar.

        El promedio solo puede ocultar cosas: si el torso calza perfecto y las
        piernas no calzan nada, la media queda en el medio y pasa el filtro. En
        un pasillo ese es justamente el error tipico: dos personas sin camisa
        con pantalon distinto. Ver ``ReferenceGallery.gate``.
        """
        if a is None or b is None or a.band_lab.shape != b.band_lab.shape:
            return np.array([float("inf"), float("inf")], dtype=np.float32)
        diff = a.band_lab[1:] - b.band_lab[1:]
        return np.sqrt((diff ** 2).sum(axis=1)).astype(np.float32)

    def gate_distance(self, a: AppearanceSignature, b: AppearanceSignature) -> float:
        """Distancia barata en Lab entre torso y piernas.

        Esto es lo que corre contra *todos* los candidatos. Son dos restas de
        vectores de 3 floats, del orden de microsegundos, y descarta a la
        mayoria antes de tocar el scoring completo.
        """
        if a is None or b is None:
            return float("inf")
        if a.band_lab.shape != b.band_lab.shape:
            return float("inf")
        # Filas 1 y 2 = torso y piernas. La cabeza se ignora aqui: es chica,
        # suele estar borrosa y el pelo aporta poco a esta distancia.
        # Las columnas son [L relativa, a, b]; incluir L es lo que permite
        # separar ropa oscura de ropa clara, que a,b solos no distinguen.
        diff = a.band_lab[1:] - b.band_lab[1:]
        return float(np.sqrt((diff ** 2).sum(axis=1)).mean())


class ReidEncoderUnavailable(RuntimeError):
    pass


def get_encoder(name: str = "auto") -> AppearanceEncoder:
    """Fabrica de encoders.

    ``auto`` devuelve hoy el descriptor clasico. Cuando exista un encoder ReID
    se registra aqui y ``auto`` lo prefiere si sus pesos estan disponibles,
    cayendo al clasico si no. Ninguna otra parte del codigo cambia.
    """
    requested = (name or "auto").strip().lower()
    if requested in ("auto", "banded", "banded_color", "banded_color_v1", ""):
        return BandedColorEncoder()
    if requested in ("osnet", "reid"):
        raise ReidEncoderUnavailable(
            "El encoder ReID todavia no esta implementado. Usa 'auto' o implementa "
            "OSNetEncoder cumpliendo el protocolo AppearanceEncoder."
        )
    raise ValueError(f"Encoder de apariencia desconocido: {name}")
