#!/usr/bin/env python3
"""Banco de pruebas del modo Person Tracking.

Tres modos de uso:

1. Regresion sin dependencias pesadas (no necesita ultralytics ni torch)::

       python scripts/bench_person_tracking.py --synthetic

   Genera un video sintetico con varias personas, sustituye YOLO por un
   detector de referencia y comprueba que el pipeline completo encuentra al
   objetivo. Tambien mide cuanto ahorra el decode-skip.

2. Barrido de parametros del descriptor::

       python scripts/bench_person_tracking.py --sweep

   Es de donde salieron LUMA_ALPHA y LUMA_WEIGHT en descriptors.py. Si algun
   dia se cambian esos valores, hay que volver a correr esto.

3. Medicion contra un clip real::

       python scripts/bench_person_tracking.py \\
           --video output/api_jobs/<job>/downloads/clip.mp4 \\
           --reference resources/examples/persona.jpg

   Aqui si se usa YOLO de verdad. Es la unica medicion que vale para decidir si
   los umbrales por defecto sirven en una propiedad concreta.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from innova_investigation.person_tracking import descriptors as D  # noqa: E402
from innova_investigation.person_tracking import scanner as S  # noqa: E402
from innova_investigation.person_tracking.gallery import ReferenceGallery  # noqa: E402


# --------------------------------------------------------------------------
# Video sintetico
# --------------------------------------------------------------------------

TARGET_OUTFIT = ((190, 110, 40), (45, 45, 45))  # camisa azul, pantalon oscuro
DECOYS = [
    ((45, 45, 45), (190, 110, 40)),   # invertido
    ((60, 190, 80), (205, 205, 205)),  # verde / claro
    ((40, 45, 185), (45, 45, 45)),     # rojo / oscuro
]


def _draw_person(frame, x, y, h, outfit, rng):
    shirt, pants = outfit
    w = max(6, int(h * 0.38))
    x1, y1 = int(x - w / 2), int(y - h)
    x2, y2 = x1 + w, int(y)
    if x2 <= 0 or x1 >= frame.shape[1]:
        return None
    x1c, x2c = max(0, x1), min(frame.shape[1], x2)
    y1c, y2c = max(0, y1), min(frame.shape[0], y2)
    if x2c <= x1c or y2c <= y1c:
        return None
    person = np.zeros((y2 - y1, w, 3), np.uint8)
    ph = person.shape[0]
    person[0 : int(ph * 0.20)] = (150, 160, 180)
    person[int(ph * 0.20) : int(ph * 0.58)] = shirt
    person[int(ph * 0.58) :] = pants
    person = cv2.add(person, rng.integers(0, 14, person.shape, dtype=np.uint8))
    frame[y1c:y2c, x1c:x2c] = person[y1c - y1 : y2c - y1, x1c - x1 : x2c - x1]
    return (x1c, y1c, x2c, y2c)


def build_synthetic_clip(path: Path, *, seconds: int = 40, fps: int = 20, size=(640, 360)):
    """Genera un clip con el objetivo y varios senuelos, y devuelve la verdad."""
    rng = np.random.default_rng(7)
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    total = seconds * fps

    # (etiqueta, outfit, frame_entrada, frame_salida, altura)
    actors = [
        ("decoy_0", DECOYS[0], int(total * 0.02), int(total * 0.22), 150),
        ("decoy_1", DECOYS[1], int(total * 0.18), int(total * 0.40), 130),
        ("TARGET", TARGET_OUTFIT, int(total * 0.46), int(total * 0.66), 150),
        ("decoy_2", DECOYS[2], int(total * 0.60), int(total * 0.85), 140),
    ]

    truth: dict[str, tuple[float, float]] = {}
    boxes_by_frame: dict[int, list[tuple[str, tuple[int, int, int, int]]]] = {}

    background = np.full((height, width, 3), 70, np.uint8)
    cv2.rectangle(background, (0, 0), (width, int(height * 0.35)), (95, 92, 88), -1)
    cv2.rectangle(background, (0, int(height * 0.35)), (width, height), (58, 60, 64), -1)

    for frame_index in range(total):
        frame = background.copy()
        frame = cv2.add(frame, rng.integers(0, 8, frame.shape, dtype=np.uint8))
        for label, outfit, enter, leave, person_h in actors:
            if not (enter <= frame_index < leave):
                continue
            progress = (frame_index - enter) / max(1, leave - enter)
            x = int(width * (0.08 + 0.84 * progress))
            y = int(height * 0.92)
            box = _draw_person(frame, x, y, person_h, outfit, rng)
            if box:
                boxes_by_frame.setdefault(frame_index, []).append((label, box))
                start, _end = truth.get(label, (frame_index / fps, 0.0))
                truth[label] = (start, frame_index / fps)
        writer.write(frame)
    writer.release()
    return truth, boxes_by_frame


def make_stub_detector(boxes_by_frame):
    """Detector de referencia: devuelve la verdad en vez de correr YOLO.

    Permite validar TODO el pipeline (decode-skip, ByteTrack, cascada, scoring)
    sin instalar ultralytics ni torch, que es lo que hace este banco utilizable
    en CI.
    """
    state = {"calls": 0, "frames": 0}
    order: list[int] = []

    def stub(frames, confidence=None, imgsz=None):
        state["calls"] += 1
        state["frames"] += len(frames)
        out = []
        for _ in frames:
            frame_index = order.pop(0) if order else -1
            detections = [
                {"bbox": list(box), "confidence": 0.86}
                for _label, box in boxes_by_frame.get(frame_index, [])
            ]
            out.append(detections)
        return out

    return stub, state, order


# --------------------------------------------------------------------------
# Medicion de decode-skip
# --------------------------------------------------------------------------

def measure_decode(video_path: Path, sample_every_seconds: float) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    step = max(1, int(round(sample_every_seconds * fps)))

    # Metodo actual del runtime: read() en todos los frames, descartar por modulo.
    capture = cv2.VideoCapture(str(video_path))
    started = time.perf_counter()
    index = decoded = kept = 0
    while True:
        ok, _frame = capture.read()
        if not ok:
            break
        decoded += 1
        if index % step == 0:
            kept += 1
        index += 1
    capture.release()
    read_seconds = time.perf_counter() - started

    # Metodo nuevo: grab() para avanzar, retrieve() solo en las muestras.
    capture = cv2.VideoCapture(str(video_path))
    started = time.perf_counter()
    index = decoded2 = kept2 = 0
    while True:
        if not capture.grab():
            break
        if index % step == 0:
            ok, _frame = capture.retrieve()
            if ok:
                decoded2 += 1
                kept2 += 1
        index += 1
    capture.release()
    grab_seconds = time.perf_counter() - started

    return {
        "totalFrames": total,
        "step": step,
        "readAll": {"seconds": round(read_seconds, 3), "decoded": decoded, "used": kept},
        "grabSkip": {"seconds": round(grab_seconds, 3), "decoded": decoded2, "used": kept2},
        "speedup": round(read_seconds / grab_seconds, 2) if grab_seconds > 0 else 0.0,
    }


# --------------------------------------------------------------------------
# Barrido de parametros del descriptor
# --------------------------------------------------------------------------

def _synthetic_person(shirt, pants, h=160, w=60, noise=6, gain=1.0, cast=(1.0, 1.0, 1.0)):
    rng = np.random.default_rng(3)
    img = np.zeros((h, w, 3), np.uint8)
    img[0 : int(h * 0.20)] = (150, 160, 180)
    img[int(h * 0.20) : int(h * 0.58)] = shirt
    img[int(h * 0.58) :] = pants
    img = cv2.add(img, rng.integers(0, noise, img.shape, dtype=np.uint8)).astype(np.float32)
    return np.clip(img * gain * np.array(cast, np.float32), 0, 255).astype(np.uint8)


def control_pairs():
    blue, dark = TARGET_OUTFIT
    white, green, red, grey = (205, 205, 205), (60, 190, 80), (40, 45, 185), (120, 120, 120)
    positives = [
        ("escala distinta", _synthetic_person(blue, dark), _synthetic_person(blue, dark, h=110, w=40, noise=10)),
        ("camara +40% luz", _synthetic_person(blue, dark), _synthetic_person(blue, dark, h=140, w=52, gain=1.4)),
        ("camara -35% luz", _synthetic_person(blue, dark), _synthetic_person(blue, dark, h=140, w=52, gain=0.65)),
        ("tinte calido", _synthetic_person(blue, dark), _synthetic_person(blue, dark, h=140, w=52, cast=(0.85, 1.0, 1.15))),
        ("todo negro", _synthetic_person(dark, dark), _synthetic_person(dark, dark, h=120, w=45, gain=1.25)),
    ]
    negatives = [
        ("invertida", _synthetic_person(blue, dark), _synthetic_person(dark, blue)),
        ("negro vs blanco", _synthetic_person(dark, dark), _synthetic_person(white, white)),
        ("osc-clr vs clr-osc", _synthetic_person(dark, white), _synthetic_person(white, dark)),
        ("verde/blanco", _synthetic_person(blue, dark), _synthetic_person(green, white)),
        ("roja/oscuro", _synthetic_person(blue, dark), _synthetic_person(red, dark)),
        ("negro vs gris", _synthetic_person(dark, dark), _synthetic_person(grey, grey)),
    ]
    return positives, negatives


def run_control(verbose: bool = True) -> dict:
    encoder = D.get_encoder("auto")
    positives, negatives = control_pairs()
    rows = []
    pos_sim, neg_sim, pos_gate, neg_gate = [], [], [], []
    for label, a, b in positives:
        sa, sb = encoder.encode(a), encoder.encode(b)
        sim, gate = encoder.similarity(sa, sb), encoder.gate_distance(sa, sb)
        pos_sim.append(sim); pos_gate.append(gate)
        rows.append(("MISMA", label, sim, gate))
    for label, a, b in negatives:
        sa, sb = encoder.encode(a), encoder.encode(b)
        sim, gate = encoder.similarity(sa, sb), encoder.gate_distance(sa, sb)
        neg_sim.append(sim); neg_gate.append(gate)
        rows.append(("OTRA", label, sim, gate))

    if verbose:
        print(f"{'':6s} {'caso':22s} {'sim':>6s} {'gate':>7s}")
        print("-" * 46)
        for kind, label, sim, gate in rows:
            print(f"{kind:6s} {label:22s} {sim:6.3f} {gate:7.1f}")

    return {
        "minPositiveSim": round(min(pos_sim), 4),
        "maxNegativeSim": round(max(neg_sim), 4),
        "simMargin": round(min(pos_sim) - max(neg_sim), 4),
        "maxPositiveGate": round(max(pos_gate), 2),
        "minNegativeGate": round(min(neg_gate), 2),
        "gateMargin": round(min(neg_gate) - max(pos_gate), 2),
    }


def run_sweep() -> None:
    positives, negatives = control_pairs()
    original = (D.LUMA_ALPHA, D.LUMA_WEIGHT)
    print(f"{'alpha':>6s} {'luma_w':>7s} | {'minPOS':>7s} {'maxNEG':>7s} {'margen':>7s}")
    print("-" * 46)
    best = None
    try:
        for alpha, weight in itertools.product([0.0, 0.3, 0.45, 0.6, 0.8, 1.0], [0.5, 1.0, 1.6, 2.0, 2.6, 3.2]):
            D.LUMA_ALPHA, D.LUMA_WEIGHT = alpha, weight
            encoder = D.BandedColorEncoder()
            ps = [encoder.similarity(encoder.encode(a), encoder.encode(b)) for _l, a, b in positives]
            ns = [encoder.similarity(encoder.encode(a), encoder.encode(b)) for _l, a, b in negatives]
            margin = min(ps) - max(ns)
            if best is None or margin > best[2]:
                best = (alpha, weight, margin)
            print(f"{alpha:6.2f} {weight:7.1f} | {min(ps):7.3f} {max(ns):7.3f} {margin:7.3f}")
    finally:
        D.LUMA_ALPHA, D.LUMA_WEIGHT = original
    print(f"\nMejor: LUMA_ALPHA={best[0]}  LUMA_WEIGHT={best[1]}  margen={best[2]:.3f}")
    print(f"Valores actuales en descriptors.py: LUMA_ALPHA={original[0]}  LUMA_WEIGHT={original[1]}")


# --------------------------------------------------------------------------
# Escenarios completos
# --------------------------------------------------------------------------

def run_synthetic(workdir: Path) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    clip = workdir / "synthetic_hallway.mp4"

    print("== 1. Control del descriptor ==")
    control = run_control()
    print(f"\nmargen similitud: {control['simMargin']:+.3f}   margen gate: {control['gateMargin']:+.1f}\n")

    print("== 2. Generando clip sintetico ==")
    truth, boxes_by_frame = build_synthetic_clip(clip)
    for label, (start, end) in sorted(truth.items()):
        print(f"   {label:9s} visible {start:6.1f}s -> {end:6.1f}s")

    print("\n== 3. Decode-skip vs read() completo ==")
    decode = measure_decode(clip, 2.0)
    print(f"   read() todo : {decode['readAll']['seconds']:6.3f}s  decodifica {decode['readAll']['decoded']:5d} usa {decode['readAll']['used']:4d}")
    print(f"   grab/retrieve:{decode['grabSkip']['seconds']:6.3f}s  decodifica {decode['grabSkip']['decoded']:5d} usa {decode['grabSkip']['used']:4d}")
    print(f"   speedup de decodificacion: {decode['speedup']}x")

    print("\n== 4. Pipeline completo (detector de referencia) ==")
    stub, state, order = make_stub_detector(boxes_by_frame)
    original_collect = S.collect_tracklets

    def collect_with_order(**kwargs):
        # El stub necesita saber que frame le toca; se reconstruye el orden de
        # muestreo con los mismos parametros que usa el escaner.
        capture = cv2.VideoCapture(str(kwargs["video_path"]))
        fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        step = max(1, int(round(max(kwargs["sample_every_seconds"], 0.05) * fps)))
        first = max(0, int(round(kwargs.get("start_seconds", 0.0) * fps)))
        last = total if kwargs.get("end_seconds") is None else min(total, int(round(kwargs["end_seconds"] * fps)))
        order.clear()
        order.extend(range(first, last or total, step))
        return original_collect(**kwargs)

    S.detect_people_batch = stub
    S.collect_tracklets = collect_with_order
    try:
        gallery = ReferenceGallery()
        reference = _synthetic_person(*TARGET_OUTFIT, h=150, w=57)
        assert gallery.add_positive_crop(reference, source="referencia_operador")

        started = time.perf_counter()
        result = S.scan_clip_for_target(
            video_path=clip,
            gallery=gallery,
            coarse_step_seconds=2.0,
            refine_step_seconds=0.5,
        )
        elapsed = time.perf_counter() - started
    finally:
        S.collect_tracklets = original_collect

    stats = result["stats"]
    print(f"   frames del clip        : {stats['framesTotal']}")
    print(f"   frames decodificados   : {stats['framesDecoded']}  ({stats['decodeSavedRatio']*100:.0f}% ahorrado)")
    print(f"   llamadas al detector   : {state['calls']} (para {state['frames']} frames -> lotes de {state['frames']/max(1,state['calls']):.1f})")
    print(f"   tracklets construidos  : {stats['tracklets']}")
    print(f"   filtrados por el gate  : {stats['trackletsGatedOut']}")
    print(f"   scoreados completos    : {stats['trackletsScored']}")
    print(f"   ventanas refinadas     : {result['refineWindows']}")
    print(f"   tiempo total           : {elapsed:.2f}s")

    print("\n   candidatos (ordenados por score):")
    target_start, target_end = truth["TARGET"]
    rank_of_target = None
    for rank, candidate in enumerate(result["candidates"][:6], start=1):
        overlaps = not (candidate.last_seconds < target_start - 2 or candidate.first_seconds > target_end + 2)
        mark = "  <-- OBJETIVO" if overlaps else ""
        if overlaps and rank_of_target is None:
            rank_of_target = rank
        print(
            f"     #{rank} score={candidate.score:.3f} gate={candidate.gate_distance:6.1f} "
            f"{candidate.first_seconds:6.1f}s-{candidate.last_seconds:6.1f}s hits={candidate.hit_count}{mark}"
        )

    print("\n== Resultado ==")
    problems = []
    if control["simMargin"] <= 0:
        problems.append("el descriptor no separa positivos de negativos")
    if control["gateMargin"] <= 5:
        problems.append("el gate no tiene margen suficiente")
    if rank_of_target != 1:
        problems.append(f"el objetivo no quedo en el puesto 1 (quedo en {rank_of_target})")
    if stats["decodeSavedRatio"] < 0.5:
        problems.append("el decode-skip no esta ahorrando")

    if problems:
        for problem in problems:
            print(f"   FALLO: {problem}")
        return 1
    print(f"   OK: objetivo en el puesto 1, {stats['decodeSavedRatio']*100:.0f}% de decodificacion ahorrada,")
    print(f"       {stats['trackletsGatedOut']}/{stats['tracklets']} tracklets descartados por el filtro barato.")
    return 0


def run_real(video: Path, reference: Path, args) -> int:
    """Medicion contra material real. Aqui si se usa YOLO."""
    crop = cv2.imread(str(reference))
    if crop is None:
        print(f"No pude leer la referencia: {reference}")
        return 1

    gallery = ReferenceGallery(match_threshold=args.threshold, gate_distance=args.gate)
    if not gallery.add_positive_crop(crop, source=str(reference)):
        print("La referencia es demasiado pequena para construir una firma.")
        return 1

    print(f"clip      : {video}")
    print(f"referencia: {reference}  ({crop.shape[1]}x{crop.shape[0]})")
    print(f"umbral    : {gallery.match_threshold}   gate: {gallery.gate_distance}\n")

    print("Decode-skip:")
    decode = measure_decode(video, args.coarse)
    print(f"   read() todo   : {decode['readAll']['seconds']:6.2f}s")
    print(f"   grab/retrieve : {decode['grabSkip']['seconds']:6.2f}s   ({decode['speedup']}x)\n")

    started = time.perf_counter()
    result = S.scan_clip_for_target(
        video_path=video,
        gallery=gallery,
        coarse_step_seconds=args.coarse,
        refine_step_seconds=args.refine,
        on_progress=lambda stage, detail, ratio: print(f"   [{stage}] {detail}", end="\r"),
    )
    elapsed = time.perf_counter() - started

    stats = result["stats"]
    print(" " * 100, end="\r")
    print(f"duracion del clip     : {result['durationSeconds']}s")
    print(f"tiempo de analisis    : {elapsed:.1f}s  ({result['durationSeconds']/max(1e-6,elapsed):.1f}x tiempo real)")
    print(f"  decodificacion      : {stats['secondsDecode']}s")
    print(f"  deteccion (YOLO)    : {stats['secondsDetect']}s")
    print(f"  scoring apariencia  : {stats['secondsScore']}s")
    print(f"frames decodificados  : {stats['framesDecoded']} de {stats['framesTotal']} ({stats['decodeSavedRatio']*100:.0f}% ahorrado)")
    print(f"detecciones           : {stats['detections']}")
    print(f"tracklets             : {stats['tracklets']}")
    print(f"  descartados por gate: {stats['trackletsGatedOut']}")
    print(f"  scoreados completos : {stats['trackletsScored']}")
    print(f"ventanas refinadas    : {result['refineWindows']}\n")

    print("Candidatos:")
    for rank, candidate in enumerate(result["candidates"][:12], start=1):
        flag = "MATCH" if candidate.score >= gallery.match_threshold else "     "
        print(
            f"  #{rank:2d} {flag} score={candidate.score:.3f} gate={candidate.gate_distance:6.1f} "
            f"{candidate.first_seconds:8.1f}s-{candidate.last_seconds:8.1f}s hits={candidate.hit_count}"
        )
        if args.dump and candidate.crop is not None:
            out = Path(args.dump); out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"cand_{rank:02d}_score_{candidate.score:.3f}.jpg"), candidate.crop)
    if args.dump:
        print(f"\nRecortes guardados en {args.dump}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true", help="regresion completa sin YOLO")
    parser.add_argument("--sweep", action="store_true", help="barrido de parametros del descriptor")
    parser.add_argument("--control", action="store_true", help="solo la tabla de control del descriptor")
    parser.add_argument("--video", type=Path, help="clip real a analizar")
    parser.add_argument("--reference", type=Path, help="recorte de la persona objetivo")
    parser.add_argument("--coarse", type=float, default=2.0)
    parser.add_argument("--refine", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--gate", type=float, default=34.0)
    parser.add_argument("--dump", type=str, default="", help="carpeta donde guardar los recortes candidatos")
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/person_tracking_bench"))
    args = parser.parse_args()

    if args.sweep:
        run_sweep(); return 0
    if args.control:
        run_control(); return 0
    if args.video:
        if not args.reference:
            parser.error("--video necesita --reference")
        return run_real(args.video, args.reference, args)
    return run_synthetic(args.workdir)


if __name__ == "__main__":
    raise SystemExit(main())
