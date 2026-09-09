# Modo 4: Person Tracking

Rastreo de una persona de referencia en grabaciones historicas, sobre una
camara a la vez, con el investigador decidiendo el salto a la siguiente camara.

Implementado sin tocar ningun flujo existente: `api_server.py` solo gana dos
lineas (`import` + `include_router`).

---

## 1. Que habia antes

El modo `person_tracking` del frontend era una fachada. En
`AIInvestigationPage.jsx::handleRun` (~linea 2038):

```js
if (activeMode === MODE_PERSON_TRACKING) {
  return runFirstAppearance({ ..., extraFormFields: { discoveryType: "person_tracking" } });
}
```

Llamaba a `POST /api/investigation/first-appearance`, el endpoint del modo
objeto. `discoveryType` y `targetType` no los leia nadie en el backend. Osea que
una persona se buscaba con `quick_scan_clip()` -> `SimilaritySearcher`, que es
template matching multiescala sobre el frame completo: correcto para un objeto
rigido, equivocado para alguien que camina, gira y cambia de escala.

Ademas el rango estaba topado a `FIRST_APPEARANCE_MAX_RANGE_SECONDS = 300`. Con
mas de 5 minutos la UI desviaba a `static-object-discovery`.

El endpoint que si era consciente de personas, `track-person`, tenia cuatro
cuellos de botella medibles:

| Problema | Donde | Efecto |
|---|---|---|
| Decodifica el 100% de los frames para usar el 5% | `_scan_clip_for_person_references`: `cap.read()` y luego descarta por modulo | se paga el decode completo del clip |
| YOLO frame por frame | `detector.predict(frame, ...)` | sin batching |
| Scorea cada deteccion de cada frame | mismo bucle | miles de comparaciones redundantes de la misma persona |
| Sin tracker real | `_group_person_hits_into_tracks`, IoU post-hoc con ventana de 3s | con muestreo de 2s una persona se parte en varios tracks |

Y el scoring de identidad era un histograma **global** del recorte:

```python
score = 0.34*color_hist + 0.24*ORB + 0.26*structure + 0.16*aspect
```

Un histograma global mezcla camisa, pantalon, piel y fondo en un solo vector.
"Camisa azul con pantalon negro" y "camisa negra con pantalon azul" salen casi
identicas.

---

## 2. Que se agrego

```text
src/innova_investigation/
  person_tracking/
    __init__.py
    descriptors.py                   # firma de apariencia por bandas corporales
    detector.py                      # YOLO por lotes, reusa el modelo ya cacheado
    tracklets.py                     # ByteTrack + acumulacion + mejores recortes
    gallery.py                       # galeria de referencia, gate y umbral adaptativo
    scanner.py                       # decode-skip, cascada, pasada gruesa + refinamiento
  services/person_tracking_service.py    # bucle de chunks, job, artifacts
  controllers/person_tracking_controller.py
  schemas/person_tracking.py
scripts/bench_person_tracking.py     # banco de pruebas y calibracion
docs/MODE_PERSON_TRACKING.md         # este documento
```

Reutiliza sin modificar: bridges Hikvision/Dahua, `download_service`,
`ensure_openable_clip`, `extract_video_segment`, `core/job_store`,
`artifact_service`, `integrations/nvr_profiles`, y el modelo YOLO que ya carga
`person_detection_service._get_person_detector`.

Dependencias nuevas: **ninguna**. `supervision>=0.28` (que trae ByteTrack) ya
estaba en `pyproject.toml`.

---

## 3. El algoritmo

### 3.1 Firma de referencia — `descriptors.py`

El operador sube la imagen y marca el rectangulo sobre la persona. El sistema
corre YOLO sobre ese recorte para **ajustar la caja al cuerpo real** (el
operador siempre incluye medio pasillo); si no detecta a nadie ahi, usa el
recorte tal cual en vez de fallar.

El descriptor parte el cuerpo en tres bandas horizontales:

| Banda | Rango vertical | Peso |
|---|---|---|
| cabeza | 0 - 20% | 0.12 |
| torso | 20 - 58% | 0.50 |
| piernas | 58 - 100% | 0.38 |

Cada banda se describe con tres bloques, cada uno normalizado por separado:

- **HSV (H,S)** — separa colores saturados: camisa roja, chaleco amarillo.
- **Lab (a,b)** — cromaticidad pura, aguanta mejor los cambios de exposicion.
- **L parcialmente normalizada** — ver abajo, es la parte que costo calibrar.

Ademas se conserva solo la franja **central del 62% del ancho**, porque un bbox
de persona siempre trae fondo en las esquinas.

#### La L parcialmente normalizada

Este fue el punto no obvio. La primera version usaba solo (a,b) de Lab para
ganar invarianza a la luz. Resultado medido: **gris oscuro y blanco puntuaban
0.936 de similitud**, porque ambos son acromaticos y caen en el mismo bin. El
descriptor era ciego a si la ropa era clara u oscura, que en CCTV es de las
senales mas importantes.

La segunda version uso L *totalmente* relativa a la mediana del recorte. Rompio
igual y peor: una persona toda de negro y otra toda de blanco quedaban
identicas, porque en ambas cada banda esta "a la altura de su propia mediana",
y ademas el filtro barato quedaba con distancia ~1.0 entre personas distintas.

La solucion es compensar **a medias**:

```
L_ajustada = L - LUMA_ALPHA * (mediana_L_del_recorte - 128)
```

`LUMA_ALPHA = 0.45` y `LUMA_WEIGHT = 2.0` salieron del barrido en
`scripts/bench_person_tracking.py --sweep`. Compensa la mayor parte del cambio
de exposicion y conserva el dato de si la ropa es clara u oscura.

La normalizacion de color es **gray-world seguido de CLAHE sobre L**: primero se
quita el tinte de la camara, despues se iguala el contraste. En el barrido esta
combinacion supero claramente a cualquiera de las dos por separado.

#### Resultados medidos (banco de control)

```
                                  sim    gate
MISMA  escala distinta          0.936     2.8
MISMA  camara +40% luz          0.809    13.5
MISMA  camara -35% luz          0.728    14.8
MISMA  tinte calido             0.922     1.9
MISMA  toda de negro            0.817     7.5
OTRA   invertida azul/oscuro    0.153    76.2
OTRA   negro vs blanco          0.393    89.3
OTRA   osc-clr vs clr-osc       0.281   161.3
OTRA   verde/blanco             0.430   101.2
OTRA   roja/oscuro              0.390    43.2
OTRA   negro vs gris            0.390    43.8

margen de similitud: +0.297    margen del gate: +28.4
```

Reproducible con `python scripts/bench_person_tracking.py --control`.

> Advertencia honesta: son figuras sinteticas de color plano. La ropa real tiene
> textura, los recortes traen fondo y la gente gira. Los numeros absolutos van a
> ser peores con material real. Lo que si transfiere es el **orden relativo** de
> las decisiones de diseno, que es para lo que se uso el banco.

### 3.2 Cascada: el filtro barato primero — `gallery.py`

Antes del scoring completo, cada candidato pasa por una distancia Lab entre las
bandas de torso y piernas: dos restas de vectores de 3 floats.

En el banco de control **los negativos mueren todos en ese filtro** (gate >= 43,
umbral 34), sin llegar nunca al scoring de histogramas. Ese es todo el argumento
de eficiencia del modo.

`DEFAULT_GATE_DISTANCE = 34.0` esta puesto hacia el lado permisivo a proposito:
en una investigacion un falso positivo lo descarta el investigador de un
vistazo, un falso negativo no vuelve a aparecer nunca.

### 3.3 Tracklets — `tracklets.py`

ByteTrack agrupa detecciones en tracklets. La unidad de trabajo pasa a ser la
persona-en-un-tramo, no el frame: de cada tracklet se eligen los **3 mejores
recortes** por `confianza x area x nitidez` (varianza del Laplaciano) y solo
esos se scorean.

#### El problema de asociacion con muestreo escaso, y como se resolvio

ByteTrack asocia por IoU. Con muestreo cada 0.5s una persona se desplaza media
caja, la IoU cae a ~0.25 y la asociacion falla. **Subir
`minimum_matching_threshold` no ayuda en nada**: en ByteTrack los tracks aun sin
confirmar se matchean en una tercera ronda con un umbral *fijo* de 0.7 de
distancia IoU. Medido:

```
muestreo  min_match |  detec  tracklets  hits/tracklet
    0.50       0.75 |     69         69           1.00
    0.50       0.85 |     69         69           1.00
    0.50       0.92 |     69         69           1.00
    0.50       0.97 |     69         69           1.00
```

La solucion es **inflar las cajas que se le entregan al tracker** alrededor de su
centro (`motion_gate_scale`), para compensar el desplazamiento entre muestras.
Las cajas infladas no salen de ahi: lo que se guarda en el tracklet y lo que se
recorta para el descriptor son las cajas originales; el tracker solo aporta el
id. Medido, con la verdad conocida del clip sintetico:

```
muestreo  inflacion |  detec  tracklets  hits/tr  identidades_mezcladas
    0.50       1.00 |     69         69     1.00                      0
    0.50       1.50 |     69          8     8.62                      0
    0.50       1.90 |     69          8     8.62                      0
    0.25       1.00 |    139          8    17.38                      0
```

De 69 tracklets a 8, con cero identidades fusionadas. El tope es 2.0: inflar mas
empieza a mezclar personas distintas que caminan cerca.

**Limite que queda en pie:** a 1s o 2s de muestreo no hay inflacion que salve la
asociacion, porque la persona se mueve mas de una caja entera. Es intencional:
la pasada gruesa no necesita identidad, solo necesita decidir donde mirar.

### 3.4 Escaner — `scanner.py`

**Decode-skip.** `cap.grab()` avanza el decodificador sin reconstruir la imagen;
`cap.retrieve()` solo en las muestras. Medido:

| Resolucion | Muestreo | `read()` todo | `grab`/`retrieve` | Speedup |
|---|---|---|---|---|
| 640x360 | 1.0s | 0.167s | 0.063s | 2.66x |
| 1280x720 | 1.0s | 0.594s | 0.237s | 2.51x |
| 1280x720 | 2.0s | 0.529s | 0.234s | 2.26x |
| 1920x1080 | 2.0s | 1.074s | 0.477s | 2.25x |

Consistente ~2.2-2.7x. (En el diseno inicial estime "3-8x"; el numero real
medido es este. Con H.264 real de NVR puede variar segun el GOP.)

**Lotes.** Se acumulan 12 frames muestreados y se hace una sola llamada a
`predict`.

**Dos pasadas.** La gruesa (2.0s por defecto) no intenta acertar, solo decide
donde mirar; su umbral es deliberadamente permisivo
(`match_threshold - 0.16`). El refinamiento (0.4s) corre **solo** sobre las
ventanas marcadas, re-posicionando el mismo `VideoCapture` en vez de extraer un
archivo con ffmpeg como hace hoy `track-person`.

### 3.5 Bucle de chunks — `person_tracking_service.py`

Mismo patron que `start_roi_interaction_search`: se descargan bloques de 12
minutos, se analiza cada uno, se publican resultados parciales
(`update_job_partial`) para que la UI muestre candidatos mientras sigue
buscando, y se respeta la cancelacion. Tres fallos de descarga seguidos abortan
el job (casi siempre son credenciales o red).

Un bloque que no produjo ningun candidato **se borra del disco**: pueden ser
horas de video por investigacion.

---

## 4. API

### `POST /api/investigation/person-tracking/search`

`multipart/form-data`. **No tiene tope de rango**: se puede pedir un dia
entero, lo que crece es el tiempo, no el riesgo de que falle la descarga.

| Campo | Tipo | Default | Nota |
|---|---|---|---|
| `queryImage` | file | — | imagen donde aparece la persona |
| `personRoi` | string | "" | ROI normalizada `{x,y,width,height}` o `x,y,w,h`. Sin ella se asume que la imagen ya es el recorte |
| `vendor`, `host`, `sdkPort`, `httpPort` | | | se completan desde el backend Java si vienen vacios |
| `nvrId`, `nvrName`, `username`, `password` | | | misma cascada de credenciales del resto del runtime |
| `cameraId`, `cameraName`, `logicalChannel` | | | `logicalChannel` obligatorio |
| `startDt`, `endDt` | ISO local | — | deben ser anteriores a ahora |
| `chunkMinutes` | float | 12.0 | 2 - 30 |
| `coarseStepSeconds` | float | 2.0 | 0.5 - 8 |
| `refineStepSeconds` | float | 0.4 | 0.15 - 1.0 (por encima de 1s ByteTrack deja de asociar) |
| `matchThreshold` | float | 0.55 | 0.2 - 0.95 |
| `gateDistance` | float | 34.0 | 10 - 120 |
| `maxSegments` | int | 24 | 4 - 100 |
| `evidenceClipSeconds` | float | 6.0 | 2 - 30 |
| `keepChunkClips` | bool | false | conservar los clips descargados |

Respuesta: `{ "jobId": "...", "mode": "person_tracking", ... }`

### Polling

`GET /api/investigation/jobs/{job_id}` — el endpoint que ya existia, sin
cambios. Devuelve `partialResult` mientras corre y `result` al terminar.

`POST /api/investigation/jobs/{job_id}/cancel` — tambien el existente.

### Forma del resultado

```json
{
  "mode": "person_tracking",
  "segments": [{
    "segmentId": "seg-001",
    "cameraId": "42",
    "cameraName": "B14 FL6 Hallway2",
    "logicalChannel": 3,
    "score": 0.973,
    "rawScore": 0.973,
    "gateDistance": 4.9,
    "startDt": "2026-07-05T11:00:18",
    "endDt":   "2026-07-05T11:00:26",
    "durationSeconds": 7.2,
    "offsetSeconds": 18.0,
    "hitCount": 19,
    "isMatch": true,
    "chunkIndex": 1,
    "bbox": [305, 181, 362, 331],
    "cropUrl":  ".../seg_001_score_0.973_crop.jpg",
    "frameUrl": ".../seg_001_score_0.973_frame.jpg",
    "clipUrl":  ".../seg_001_score_0.973_clip.mp4"
  }],
  "reference": { "referencePath": "...", "sourceBox": [...], "snappedToDetection": true, "cropSize": [76, 200] },
  "gallery":   { "encoder": "banded_color_v1", "positives": 1, "negatives": 0, "matchThreshold": 0.55, "gateDistance": 34.0 },
  "summary":   { "chunksProcessed": 3, "chunksFailed": 0, "segmentsFound": 3, "matchesFound": 3,
                 "elapsedSeconds": 4.58, "limitations": [ "..." ] }
}
```

---

## 5. Frontend (ya conectado)

Tres archivos tocados en `FrontendDashboardInnova`, todos con cambios acotados.

### `src/App/helper/investigationMvpApi.js`

Dos exports nuevos, mismo patron que los starters existentes:

- `getInvestigationMvpPersonTrackingSearchUrl()` — respeta el override de
  localStorage y `VITE_INVESTIGATION_MVP_PERSON_TRACKING_ENDPOINT` si algun dia
  hace falta apuntarlo a otro lado.
- `startPersonTrackingSearch(formData)` — POST multipart.

Resuelve a `<base>/investigation/person-tracking/search`. Con la configuracion
actual (`VITE_INVESTIGATION_MVP_URL=http://127.0.0.1:8512/api`) eso es
`http://127.0.0.1:8512/api/investigation/person-tracking/search`, que es
exactamente la ruta del router.

### `src/App/pages/AIInvestigation/AIInvestigationPage.jsx`

- `runPersonTrackingSearch()` — arma su propio FormData y hace el polling.
  **No** pasa por `executeInvestigationJob`: ese helper esta armado para el
  contrato del modo objeto (`deferDeepSearch`, `investigationRadius`,
  `maxInitialClipSeconds`) y meterle condicionales habria puesto en riesgo tres
  modos que ya funcionan.
- El branch `MODE_PERSON_TRACKING` de `handleRun` ya no llama a
  `runFirstAppearance`.
- `normalizePersonTrackingSegments()` traduce los segmentos del backend a la
  forma de "hit" que la consola ya sabe pintar (`crop_url`, `frame_url`,
  `score`, `timestamp_label`...). **Este es el truco que evita reescribir las
  2.000 lineas del OpsConsole**: se engancha en los dos getters que ya existian
  (`getObjectHitFromResult` y `getObjectMatchCandidatesFromResult`) y todo lo de
  abajo funciona sin cambios.
- `normalizePersonRoi()` recorta el rectangulo del investigador a [0,1] y
  descarta los demasiado chicos, para no comerse un 400 por un arrastre
  descuidado.
- El timeout del polling sube a 6 horas para este modo (era 45 minutos, que no
  alcanzan para barrer un dia por bloques).

Los sliders de `coarseStepSeconds` / `refineStepSeconds` del modo objeto **no**
se reusan: ahi "coarse" son 8s por defecto, demasiado escaso para una persona.
Se dejan los valores del backend. El de similitud si se reusa como
`matchThreshold`, que es el mismo concepto y le da al investigador una perilla
de sensibilidad.

### `src/App/pages/AIInvestigation/AIInvestigationOpsConsole.jsx`

- El panel derecho mostraba metricas de ejemplo hardcodeadas
  (`Stability / High / 82`). En modo persona ahora muestra los numeros reales:
  coincidencia, permanencia, detecciones y cuantos candidatos pasaron el umbral.
- El panel "Seguimiento entre camaras" muestra el resumen del barrido: bloques
  analizados, fallidos, candidatos, umbral y tiempo. Si no hubo candidatos,
  explica que hacer.
- Se corrigio el texto de ayuda del paso 1.

El resto ya existia y no se toco: la subida de imagen, el `RoiPicker` para
marcar a la persona, el selector de camara, el rango de fechas y los seis pasos
del wizard.

### Verificado

- Los tres modulos los transforma el Vite del proyecto sin error
  (comprobado pidiendoselos al dev server, no con un compilador aparte).
- El mapeo `segments -> candidatos` probado con el payload real que produjo el
  backend en su smoke test.
- Regresiones de los modos que ya funcionaban (objeto, ROI, resultado nulo,
  person_tracking sin segmentos): todas pasan.

### Flujo para el usuario

1. Modo **Person Tracking**.
2. Sube una foto donde aparezca la persona.
3. Marca el rectangulo sobre ella (opcional: sin el, se asume que la imagen ya
   es el recorte).
4. Elige NVR y camara.
5. Elige dia y rango de horas. **Sin tope de 5 minutos**: se puede pedir un dia
   entero.
6. "Buscar persona". Los candidatos van apareciendo por bloques mientras corre,
   con recorte, frame anotado y microclip de evidencia cada uno.

## 6. Como verificarlo

```bash
# regresion completa, sin YOLO ni torch (sirve en CI)
python scripts/bench_person_tracking.py --synthetic

# tabla de control del descriptor
python scripts/bench_person_tracking.py --control

# recalibrar LUMA_ALPHA / LUMA_WEIGHT si se tocan
python scripts/bench_person_tracking.py --sweep

# la unica medicion que vale de verdad: material real de la propiedad
python scripts/bench_person_tracking.py \
    --video output/api_jobs/<job>/downloads/chunk_0001/clip.mp4 \
    --reference resources/examples/persona.jpg \
    --dump /tmp/candidatos
```

`--synthetic` falla con codigo 1 si el objetivo deja de salir en el puesto 1, si
el descriptor deja de separar positivos de negativos, si el gate pierde margen o
si el decode-skip deja de ahorrar.

---

## 7. Correcciones tras la primera corrida real (job d02c170c)

La primera corrida sobre material real (cámara BldgA FL2 Chute, 22:00-22:10)
destapó cinco cosas. Todas están corregidas.

### 7.1 El 80% del tiempo no era IA

El job tardó 317s. Medido: descarga 27s, análisis 38s. Los otros **252s eran
ffmpeg**: se estaba usando `ensure_openable_clip`, que además de devolver un
clip usable lo re-codifica a H.264/yuv420p *para el navegador*. Dejaba un
`_browser.mp4` de 204MB del clip completo de 10 minutos, y el escáner no
necesita eso: sólo necesita que OpenCV lo abra.

Cambiado a `ensure_analysis_clip`, que existe justo para eso y sólo
transcodifica si OpenCV no puede abrir el archivo. Los microclips de evidencia
sí siguen siendo reproducibles en el navegador, de eso se encarga
`artifact_url_for_media_path` al exponerlos.

Los otros modos siguen usando `ensure_openable_clip` sin cambios.

### 7.2 El refinamiento devolvía cero ("Permanencia 0.0s / Detecciones 1")

`cv2.set(POS_FRAMES)` no es de fiar en clips de NVR: H.264/H.265 con GOP largo,
OpenCV aterriza en el keyframe anterior, mucho más atrás, o no se mueve. Cuando
eso pasa en silencio, el refinamiento escanea un tramo donde el sujeto no está,
devuelve cero, y el resultado cae de vuelta a las detecciones sueltas de la
pasada gruesa — que a 2s de muestreo no tienen duración ni trayectoria.

Ahora se verifica dónde aterrizó de verdad y, si quedó lejos, se avanza
secuencialmente con `grab()`: más lento pero siempre correcto. Los timestamps se
calculan desde la posición **real**, nunca desde la pedida. El contador
`seekFallbacks` en `scanStats` dice cuántas veces hizo falta.

### 7.3 El refinamiento descartaba la pasada gruesa

Era `refined or promising`: si el refinamiento devolvía algo, los candidatos
gruesos se tiraban enteros, perdiendo apariciones que la pasada fina no vio (el
sujeto entra y sale del cuadro, o queda ocluido justo en las muestras densas).
Ahora se combinan y decide la deduplicación.

### 7.4 Dos tarjetas para una sola aparición

seg-001 a 37.6s y seg-002 a 36.4s eran la misma persona. La deduplicación usaba
una tolerancia fija de 1.0s y se escaparon por 0.2s. Una tolerancia fija no
puede funcionar: si se muestrea cada 2s, dos detecciones de la misma persona
pueden estar hasta 2s aparte por construcción.

Ahora la ventana se ata al paso de muestreo (1.5x) y se exige además solape de
cajas, con dos reglas:

1. **Dos detecciones sueltas** son la misma aparición si están cerca en el
   tiempo *y* sus cajas se solapan (IoU >= 0.25). Cerca en el tiempo no alcanza:
   dos personas distintas pueden estar en cuadro en el mismo instante.
2. **Una detección suelta dentro de un tramo ya aceptado** se absorbe. Aquí el
   solape de cajas no sirve — un tramo de 7 segundos tiene una sola caja
   representativa y la persona se movió durante esos 7 segundos, así que la IoU
   da casi cero contra una detección del principio del mismo tramo. Lo que vale
   es que el refinamiento ya barrió esa ventana de forma densa.

De cada grupo sobrevive el más informativo: primero el que tiene más
detecciones (trae duración real), y a igualdad, el de mejor score.

Verificado con seis casos, incluyendo los datos reales del job (IoU 0.496 entre
los dos segmentos, se fusionan) y los casos que **no** deben fusionarse: dos
personas simultáneas en puntos distintos, dos tramos que coinciden en el tiempo,
y dos apariciones separadas por minutos.

### 7.5 Device propio del modo

`INNOVA_PERSON_TRACKING_DEVICE` en el `.env` cambia el device de YOLO **sólo
para este modo**. Sin ella se hereda `PERSON_DETECTION_DEVICE` de siempre. Así
se puede poner `mps` en el Mac sin tocarle el device al modo objeto, al ROI
interaction search ni al event monitor, que están validados en CPU.

### 7.6 Diagnóstico: `scanStats`

El resultado del job ahora trae `scanStats` con frames decodificados, tracklets
construidos, cuántos murieron en el filtro barato, cuántos se scorearon,
candidatos por etapa, `seekFallbacks` y el tiempo de cada fase. Para diagnosticar
el punto 7.2 hubo que deducirlo, porque no quedaba registrado en ningún lado.

### 7.7 Gate por banda (honestidad sobre su alcance)

Se agregó un chequeo que exige que ninguna banda por sí sola se dispare, además
del promedio. La intención era atrapar el falso positivo típico: torso que calza
(dos personas sin camisa, o la misma camisa blanca que medio edificio) con
pantalón que no se parece en nada.

**En los datos reales no llega a disparar.** Con `BAND_TOLERANCE = 1.7` el
límite por banda queda en 57.8, por encima del gate promedio de 34, así que sólo
actúa en el caso patológico. Apretarlo a un valor útil (~28) rechazaría
candidatos como seg-002, que tiene la banda de torso en 22.5 *en la misma
cámara*; en otra cámara con otra luz esa distancia sube, y perder al sujeto es
más caro que un falso positivo que el investigador descarta de un vistazo.

Queda como red de seguridad, flojo a propósito. Calibrarlo de verdad necesita
confirmaciones sobre material real de varias cámaras.

---

## 8. Estado y siguientes pasos

**Hecho:** busqueda en una camara sobre rango largo, de punta a punta, con el
frontend conectado.

**Preparado pero sin endpoint todavia:** la galeria ya soporta positivos,
negativos y `recalibrate_threshold()`. Falta
`POST /person-tracking/{job}/confirm` para que el investigador marque
"es el / no es el" y la referencia crezca con recortes reales de esas camaras.
**Ese es el mayor multiplicador de precision que queda**, mas que cambiar el
algoritmo de comparacion.

**Hueco listo para ReID:** `descriptors.get_encoder()` es una fabrica y
`AppearanceEncoder` es un `Protocol`. Meter OSNet es implementar ese protocolo y
registrarlo; nada mas del pipeline cambia. Vale la pena solo despues de medir
contra material real que los descriptores clasicos se quedan cortos. Nota:
`torch` ya viene con `ultralytics`, asi que el costo de deploy es un archivo de
pesos de ~9 MB, no una dependencia nueva.

**Optimizacion gratis pendiente:** `config.py` ya lee
`INNOVA_PERSON_DETECTION_DEVICE`, hoy en `cpu`. En el Mac mini poner `mps` en el
`.env` acelera YOLO sin tocar codigo.

---

## 9. Limitaciones que hay que decirle al usuario

- Los candidatos son sugerencias que requieren revision humana. El sistema no
  afirma identidad.
- Ropa muy comun (todo el mundo de negro), poca luz, oclusion fuerte o angulo
  muy cenital reducen la precision.
- El descriptor es de apariencia: si la persona se cambia de ropa o se pone una
  chaqueta, deja de encontrarla.
- El salto entre camaras lo decide el investigador. El sistema no infiere
  topologia.
