# Innova AI Investigation Runtime Architecture

This runtime is a FastAPI service that coordinates NVR downloads, video analysis,
AI-assisted investigation jobs, and generated evidence artifacts.

The project is being organized incrementally toward a familiar controller/service
architecture, similar in spirit to a Spring Boot MVC application.

## Spring Boot Mental Model

| Spring Boot concept | Python/FastAPI equivalent | Current package |
| --- | --- | --- |
| Controller | API route handlers | `innova_investigation.api` or current `api_server.py` |
| Service | Business workflow orchestration | `innova_investigation.services` |
| Repository / DAO | Persistence and state access | `innova_investigation.core.job_store` |
| DTO / Request model | Pydantic schema | `innova_investigation.schemas` |
| External client | NVR/backend integrations | `innova_investigation.integrations` and `bridges` |
| Engine | Heavy AI/video processing logic | `investigation_api_engine.py`, `video_processor.py` |

## Current Direction

The current `api_server.py` still owns most endpoints while we refactor safely.
New functionality should avoid adding more large helpers directly to that file.
Instead:

- Put request/response models in `schemas/`.
- Put job state, metrics, and persistence helpers in `core/`.
- Put workflow logic in `services/`.
- Put NVR/backend/external-system access in `integrations/` or `bridges/`.
- Put reusable AI/video algorithms in engine modules.

## Current Package Layout

```text
src/innova_investigation/
  api_server.py              # Main app wiring and legacy investigation endpoints.
  config.py                  # Runtime paths, env settings, and feature configuration.
  controllers/               # Thin FastAPI routers, similar to Spring controllers.
  core/                      # Shared runtime state, job persistence, metrics, utilities.
  schemas/                   # Pydantic request/response DTOs.
  services/                  # Business workflows used by controllers/endpoints.
  integrations/              # Backend/NVR profile lookup and vendor-specific adapters.
  bridges/                   # Low-level Hikvision, Dahua, Uniview clients.
  event_monitor/             # Existing event-monitor module.
```

## What Has Been Extracted

- `controllers/bridge_controller.py`: owns `/api/bridge/*` routes.
- `controllers/health_controller.py`: owns `/api/health`.
- `controllers/job_controller.py`: owns job read/cancel routes.
- `controllers/artifact_controller.py`: owns artifact download/playback routes.
- `services/bridge_service.py`: resolves NVR credentials and handles camera discovery/snapshots.
- `services/artifact_service.py`: converts local job artifacts into browser-safe URLs.
- `services/artifact_delivery_service.py`: safely serves files from a job artifact folder.
- `services/job_service.py`: reads job status and requests cancellation.
- `services/live_preview_service.py`: formats live deep-search preview callbacks for the frontend.
- `services/download_service.py`: centralizes Hikvision/Dahua clip download decisions.
- `services/person_detection_service.py`: centralizes YOLO person detection, ROI interaction scans, and person candidate grouping.
- `core/job_store.py`: owns in-memory job state, persistence, metrics, and cancellation checks.
- `integrations/nvr_profiles.py`: loads NVR credentials from backend/runtime profiles.
- `integrations/dahua_playback.py`: isolates Dahua playback-channel mapping.
- `schemas/requests.py`: keeps API request DTOs out of the server file.

## Recommended Flow For New Modes

New modes such as `Person Tracking` or `Open Door` should be added as thin API
routes that delegate to services:

```text
FastAPI endpoint
  -> service coordinates the workflow
  -> integrations download clips/snapshots
  -> engines analyze video/images
  -> job_store records progress/results
  -> artifact service exposes generated evidence
```

## Person Tracking Target Design

`Person Tracking` should reuse existing engines instead of duplicating the
object-search flow:

```text
PersonTrackingService
  -> receives camera, time window, and person reference
  -> downloads candidate clip
  -> runs person re-identification/deep search
  -> returns candidate segments and evidence artifacts
  -> later delegates cross-camera suggestions to Auto Track
```

This keeps the product extensible: object search, person tracking, pending report
assistance, and open-door monitoring can share common job/evidence/reporting
infrastructure without becoming separate one-off scripts.

## Next Safe Refactor

The remaining large routes in `api_server.py` should be moved gradually into
feature controllers:

```text
controllers/investigation_controller.py
  -> roi interaction search
  -> static object discovery
  -> first appearance
  -> deep search
  -> track person
```

Those controllers should delegate to services instead of carrying workflow logic
directly. Avoid moving every workflow at once; extract one endpoint at a time and
verify that FastAPI still imports plus the frontend flow still works.
