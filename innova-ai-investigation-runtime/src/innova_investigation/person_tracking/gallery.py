"""Galeria de referencia del sujeto buscado.

La idea
-------
Buscar a alguien a partir de UNA foto es el caso mas dificil posible: esa foto
tiene una pose, una luz y un angulo, y el sujeto va a aparecer con otros tres.

La galeria existe para que la referencia deje de ser una sola imagen. Arranca
con el recorte que marco el investigador y esta preparada para crecer con los
recortes que el mismo investigador vaya confirmando ("si, es el"). Cinco
recortes reales de *estas* camaras con *esta* luz valen mas que cambiar el
algoritmo de comparacion.

Los rechazos ("no es el") tambien se guardan: son negativos duros y sirven para
penalizar candidatos que se parecen a alguien que ya se descarto, que en un
pasillo suele ser el vecino con la misma chaqueta.

Estado actual
-------------
El endpoint de confirmacion alimenta esta galeria con positivos y negativos.
Cada "si, es el" hace que la siguiente camara parta con una referencia mas
realista del sujeto bajo la luz y angulo de la propiedad.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .descriptors import AppearanceEncoder, AppearanceSignature, get_encoder


# Distancia Lab por encima de la cual un candidato ni siquiera se scorea.
#
# Calibrado con scripts/bench_person_tracking.py: sobre los casos de control, el
# mismo sujeto bajo cambios de escala, exposicion (-35% a +40%) y tinte de
# camara se queda por debajo de 15, mientras que personas con ropa distinta
# arrancan en 43. 34 deja margen amplio hacia el lado de no perder al sujeto,
# que es el error caro en una investigacion: un falso positivo lo descarta el
# investigador de un vistazo, un falso negativo no vuelve a aparecer nunca.
#
# Subirlo = mas permisivo y mas lento. Bajarlo = mas rapido y mas riesgo de
# perder al sujeto cuando cambia la luz.
DEFAULT_GATE_DISTANCE = 34.0

# Cuanto puede desviarse UNA banda por si sola, como multiplo del limite
# promedio.
#
# El promedio de torso y piernas puede esconder que una de las dos no calza en
# absoluto: torso perfecto (dos personas sin camisa, o la misma camisa blanca
# que medio edificio) + piernas completamente distintas da una media que pasa
# el filtro.
#
# HONESTIDAD SOBRE ESTE VALOR: 1.7 deja el limite por banda en 59.5 con el gate
# por defecto de 34, o sea POR ENCIMA del promedio. Para que este chequeo
# rechace algo, una banda tiene que estar sobre 59.5 mientras la otra esta bajo
# ~8, que es el caso patologico de "solo calzo por el torso". Es una red de
# seguridad, no una palanca de precision.
#
# Se probo contra los recortes reales del job d02c170c... y no llego a disparar:
# ahi el filtro lo hace el promedio. Apretarlo a un limite util (~28) rechazaria
# candidatos como seg-002, que tiene la banda de torso en 22.5 *en la misma
# camara*; en otra camara con otra luz esa distancia sube, y perder al sujeto es
# mas caro que un falso positivo que el investigador descarta de un vistazo.
#
# Para calibrarlo de verdad hacen falta confirmaciones sobre material real de
# varias camaras. Hasta entonces se queda flojo a proposito.
BAND_TOLERANCE = 1.7

# Cuanto resta parecerse a un negativo confirmado.
NEGATIVE_PENALTY_WEIGHT = 0.35


@dataclass(slots=True)
class GalleryEntry:
    signature: AppearanceSignature
    source: str
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MatchScore:
    score: float
    raw_score: float
    penalty: float
    best_positive_index: int
    gate_distance: float
    passed_gate: bool


class ReferenceGallery:
    """Conjunto de firmas positivas y negativas del sujeto."""

    def __init__(
        self,
        *,
        encoder: AppearanceEncoder | None = None,
        gate_distance: float = DEFAULT_GATE_DISTANCE,
        # En el banco de control los positivos quedan sobre 0.74 y los negativos
        # bajo 0.42. 0.55 se inclina otra vez hacia no perder al sujeto. Se
        # recalibra solo en cuanto el investigador confirma o descarta
        # candidatos (ver recalibrate_threshold).
        match_threshold: float = 0.55,
    ) -> None:
        self.encoder: AppearanceEncoder = encoder or get_encoder("auto")
        self.gate_distance = float(gate_distance)
        self.match_threshold = float(match_threshold)
        self.positives: list[GalleryEntry] = []
        self.negatives: list[GalleryEntry] = []

    # -- construccion ------------------------------------------------------

    def add_positive_crop(self, crop_bgr: np.ndarray, *, source: str, label: str = "") -> bool:
        signature = self.encoder.encode(crop_bgr)
        if signature is None:
            return False
        self.positives.append(GalleryEntry(signature=signature, source=source, label=label))
        return True

    def add_negative_crop(self, crop_bgr: np.ndarray, *, source: str, label: str = "") -> bool:
        signature = self.encoder.encode(crop_bgr)
        if signature is None:
            return False
        self.negatives.append(GalleryEntry(signature=signature, source=source, label=label))
        return True

    @property
    def is_ready(self) -> bool:
        return bool(self.positives)

    # -- scoring -----------------------------------------------------------

    def gate(self, signature: AppearanceSignature) -> tuple[bool, float]:
        """Filtro barato. Devuelve (pasa, distancia_minima).

        Corre contra todos los candidatos, por eso tiene que ser trivial: son
        dos restas de vectores de 3 floats por positivo de la galeria.

        Dos condiciones, y basta con que UN positivo de la galeria las cumpla:

        1. el promedio de las bandas por debajo de ``gate_distance``;
        2. ninguna banda por si sola por encima de
           ``gate_distance * BAND_TOLERANCE``.

        La segunda evita el falso positivo tipico: alguien cuyo torso calza pero
        cuyo pantalon no se parece en nada.
        """
        if not self.positives:
            return True, 0.0

        best = float("inf")
        passed = False
        band_limit = self.gate_distance * BAND_TOLERANCE
        for entry in self.positives:
            mean_distance = self.encoder.gate_distance(entry.signature, signature)
            best = min(best, mean_distance)
            if mean_distance > self.gate_distance:
                continue
            bands = self.encoder.band_distances(entry.signature, signature)
            if float(bands.max()) <= band_limit:
                passed = True
                break
        return passed, best

    def score(self, signature: AppearanceSignature) -> MatchScore:
        """Scoring completo. Solo debe llamarse sobre lo que paso el gate."""
        if signature is None or not self.positives:
            return MatchScore(0.0, 0.0, 0.0, -1, float("inf"), False)

        passed, gate_distance = self.gate(signature)

        best_index = -1
        best_raw = 0.0
        for index, entry in enumerate(self.positives):
            value = self.encoder.similarity(entry.signature, signature)
            if value > best_raw:
                best_raw = value
                best_index = index

        penalty = 0.0
        if self.negatives:
            worst_negative = max(
                self.encoder.similarity(entry.signature, signature) for entry in self.negatives
            )
            # Solo penaliza si se parece MAS a un descartado que al objetivo.
            penalty = max(0.0, worst_negative - best_raw) * NEGATIVE_PENALTY_WEIGHT

        final = max(0.0, min(1.0, best_raw - penalty))
        return MatchScore(
            score=round(float(final), 4),
            raw_score=round(float(best_raw), 4),
            penalty=round(float(penalty), 4),
            best_positive_index=best_index,
            gate_distance=round(float(gate_distance), 2),
            passed_gate=bool(passed),
        )

    # -- calibracion -------------------------------------------------------

    def recalibrate_threshold(self, confirmed: list[float], rejected: list[float]) -> float:
        """Reajusta el umbral segun lo que el investigador confirmo y rechazo.

        Punto medio entre el peor confirmado y el mejor rechazado. Con pocos
        datos se mantiene el umbral actual: mover el umbral con dos muestras es
        peor que no moverlo.
        """
        if len(confirmed) < 2:
            return self.match_threshold
        worst_confirmed = min(confirmed)

        if rejected:
            best_rejected = max(rejected)
            if best_rejected < worst_confirmed:
                # Aqui si hay evidencia de los dos lados: el punto medio separa
                # lo confirmado de lo descartado.
                self.match_threshold = round(float((worst_confirmed + best_rejected) / 2.0), 4)
                return self.match_threshold

        # Sin rechazos NO hay evidencia de donde va el techo, solo de donde va
        # el piso. Por eso este caso unicamente puede AFLOJAR el umbral, nunca
        # apretarlo.
        #
        # Subirlo con solo positivos es un error que se retroalimenta: se
        # confirman dos apariciones de 0.97, el umbral sube a 0.93, y la
        # siguiente camara -donde el sujeto sale mas lejos y peor iluminado, con
        # score 0.7- ya no lo encuentra. La galeria crece para encontrar MAS
        # apariciones del sujeto, no menos.
        relaxed = max(0.25, worst_confirmed - 0.04)
        self.match_threshold = round(float(min(self.match_threshold, relaxed)), 4)
        return self.match_threshold

    def to_payload(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder.name,
            "positives": len(self.positives),
            "negatives": len(self.negatives),
            "matchThreshold": round(float(self.match_threshold), 4),
            "gateDistance": round(float(self.gate_distance), 2),
            "sources": [entry.source for entry in self.positives],
        }
