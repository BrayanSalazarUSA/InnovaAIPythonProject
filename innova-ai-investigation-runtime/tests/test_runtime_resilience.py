from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from innova_investigation.controllers.health_controller import readiness
from innova_investigation.controllers.person_tracking_controller import _retry_windows_from_state
from innova_investigation.core.job_store import (
    JOBS,
    JOBS_LOCK,
    JobState,
    cleanup_expired_jobs,
    persist_job_state,
    restore_job_from_directory,
)
from innova_investigation.person_tracking.case_store import (
    CaseLeg,
    ConfirmedSighting,
    create_case,
    load_case,
    update_case,
)
from innova_investigation.schemas.person_tracking import PersonTrackingParams
from innova_investigation.services.person_tracking_service import (
    _load_segment_sequence,
    _persist_segment_sequence,
    _register_case_leg,
    build_case_report_package,
    refresh_person_tracking_case_payload,
    run_person_tracking_job,
    suggest_next_window,
)


class JobRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        with JOBS_LOCK:
            JOBS.clear()

    def tearDown(self) -> None:
        with JOBS_LOCK:
            JOBS.clear()

    def test_completed_with_warnings_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "job-warning"
            result = {"mode": "person_tracking", "summary": {"chunksFailed": 1}}
            job = JobState(
                job_id="job-warning",
                created_at="2026-09-19T10:00:00Z",
                updated_at="2026-09-19T10:05:00Z",
                status="completed_with_warnings",
                result=result,
                job_dir=job_dir,
            )
            persist_job_state(job)

            restored = restore_job_from_directory(job_dir)

            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "completed_with_warnings")
            self.assertEqual(restored.result, result)
            self.assertTrue(restored.to_payload()["completedWithWarnings"])

    def test_running_job_becomes_recoverable_error_and_keeps_partial_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "job-running"
            partial = {"mode": "person_tracking", "segments": [{"segmentId": "seg-001"}]}
            job = JobState(
                job_id="job-running",
                created_at="2026-09-19T10:00:00Z",
                updated_at="2026-09-19T10:02:00Z",
                partial_result=partial,
                job_dir=job_dir,
            )
            persist_job_state(job)

            restored = restore_job_from_directory(job_dir)

            self.assertEqual(restored.status, "error")
            self.assertEqual(restored.failure["kind"], "runtime_restart")
            self.assertTrue(restored.failure["recoverable"])
            self.assertEqual(restored.partial_result, partial)

    def test_retention_deletes_only_explicitly_eligible_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old_time = "2026-01-01T00:00:00Z"
            eligible = JobState(
                job_id="eligible",
                created_at=old_time,
                updated_at=old_time,
                status="done",
                result={},
                job_dir=root / "eligible",
                retention_eligible=True,
            )
            legacy = JobState(
                job_id="legacy",
                created_at=old_time,
                updated_at=old_time,
                status="done",
                result={},
                job_dir=root / "legacy",
                retention_eligible=False,
            )
            persist_job_state(eligible)
            persist_job_state(legacy)

            stats = cleanup_expired_jobs(
                root,
                retention_days=30,
                now=datetime(2026, 9, 19, tzinfo=timezone.utc),
            )

            self.assertEqual(stats["deleted"], 1)
            self.assertFalse((root / "eligible").exists())
            self.assertTrue((root / "legacy").exists())

    def test_readiness_uses_http_503_when_a_critical_dependency_is_down(self) -> None:
        with patch(
            "innova_investigation.controllers.health_controller.dependencies",
            return_value={"ok": False, "status": "degraded", "checks": {}},
        ):
            response = readiness()

        self.assertEqual(response.status_code, 503)


class PersonTrackingRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        with JOBS_LOCK:
            JOBS.clear()

    def tearDown(self) -> None:
        with JOBS_LOCK:
            JOBS.clear()

    def test_persisted_sequence_wins_over_truncated_visible_segments(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _persist_segment_sequence(root, 41)

            sequence = _load_segment_sequence(
                root,
                [{"segmentId": "seg-024"}],
                {"segmentSequence": 37},
            )

            self.assertEqual(sequence, 41)
            payload = json.loads((root / "segment_sequence.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["lastSequence"], 41)

    def test_warning_retry_uses_only_failed_windows(self) -> None:
        context = {
            "startDt": "2026-09-19T10:00:00",
            "endDt": "2026-09-19T10:30:00",
            "chunkMinutes": 10,
        }
        summary = {
            "failedBlocks": [
                {"startDt": "2026-09-19T10:10:00", "endDt": "2026-09-19T10:20:00"},
            ],
        }

        windows = _retry_windows_from_state(context, summary, interrupted=False)

        self.assertEqual(windows, summary["failedBlocks"])

    def test_interrupted_retry_excludes_checkpointed_blocks(self) -> None:
        context = {
            "startDt": "2026-09-19T10:00:00",
            "endDt": "2026-09-19T10:30:00",
            "chunkMinutes": 10,
        }
        summary = {
            "processedBlocks": [
                {"startDt": "2026-09-19T10:00:00", "endDt": "2026-09-19T10:10:00"},
            ],
        }

        windows = _retry_windows_from_state(context, summary, interrupted=True)

        self.assertEqual(
            windows,
            [
                {"startDt": "2026-09-19T10:10:00", "endDt": "2026-09-19T10:20:00"},
                {"startDt": "2026-09-19T10:20:00", "endDt": "2026-09-19T10:30:00"},
            ],
        )

    def test_interrupted_retry_keeps_failed_and_not_yet_started_blocks(self) -> None:
        context = {
            "startDt": "2026-09-19T10:00:00",
            "endDt": "2026-09-19T10:30:00",
            "chunkMinutes": 10,
        }
        summary = {
            "failedBlocks": [
                {"startDt": "2026-09-19T10:10:00", "endDt": "2026-09-19T10:20:00"},
            ],
            "processedBlocks": [
                {"startDt": "2026-09-19T10:00:00", "endDt": "2026-09-19T10:10:00"},
            ],
        }

        windows = _retry_windows_from_state(context, summary, interrupted=True)

        self.assertEqual(
            windows,
            [
                {"startDt": "2026-09-19T10:10:00", "endDt": "2026-09-19T10:20:00"},
                {"startDt": "2026-09-19T10:20:00", "endDt": "2026-09-19T10:30:00"},
            ],
        )

    def test_retry_does_not_replace_existing_case_confirmations(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "root-job"
            original_leg = CaseLeg(job_id="root-job", camera_id="camera-1")
            create_case(
                root_job_dir=job_dir,
                root_job_id="root-job",
                reference_path="/reference.jpg",
                match_threshold=0.55,
                gate_distance=34.0,
                leg=original_leg,
                now="2026-09-19T10:00:00Z",
            )

            def add_confirmation(state):
                state.confirmed.append(
                    ConfirmedSighting(job_id="root-job", segment_id="seg-001")
                )
                state.positives.append("/confirmed-crop.jpg")

            update_case(job_dir, add_confirmation, now="2026-09-19T10:05:00Z")
            params = PersonTrackingParams(
                vendor="hikvision",
                host="127.0.0.1",
                sdk_port=8000,
                logical_channel=1,
                start_dt=datetime(2026, 9, 19, 10, 0),
                end_dt=datetime(2026, 9, 19, 10, 30),
                camera_id="camera-1",
            )

            _register_case_leg(
                job_id="root-job",
                job_dir=job_dir,
                params=params,
                case_root_job_id="",
                reference_path="/reference-rebuilt.jpg",
                gallery=SimpleNamespace(match_threshold=0.55, gate_distance=34.0),
            )

            restored = load_case(job_dir)
            self.assertEqual(len(restored.confirmed), 1)
            self.assertIn("/confirmed-crop.jpg", restored.positives)
            self.assertEqual(len(restored.legs), 1)

    def test_case_preserves_all_initial_reference_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "root-job"
            create_case(
                root_job_dir=job_dir,
                root_job_id="root-job",
                reference_path="/reference.jpg",
                positive_paths=["/reference.jpg", "/front.jpg", "/side.jpg"],
                match_threshold=0.55,
                gate_distance=34.0,
                leg=CaseLeg(job_id="root-job"),
                now="2026-09-19T10:00:00Z",
            )

            restored = load_case(job_dir)
            self.assertEqual(restored.positives, ["/reference.jpg", "/front.jpg", "/side.jpg"])

    def test_before_window_keeps_a_clock_skew_buffer_after_sighting(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "root-job"
            create_case(
                root_job_dir=job_dir,
                root_job_id="root-job",
                reference_path="/reference.jpg",
                match_threshold=0.55,
                gate_distance=34.0,
                leg=CaseLeg(job_id="root-job"),
                now="2026-09-19T10:00:00Z",
            )

            def add_sighting(state):
                state.confirmed.append(
                    ConfirmedSighting(
                        job_id="root-job",
                        segment_id="seg-001",
                        start_dt="2026-09-19T02:28:54",
                        end_dt="2026-09-19T02:28:54",
                    )
                )

            update_case(job_dir, add_sighting, now="2026-09-19T10:05:00Z")
            with patch("innova_investigation.services.person_tracking_service._resolve_case_dirs", return_value=(job_dir, "root-job", job_dir)):
                window = suggest_next_window(
                    job_id="root-job",
                    direction="before",
                    window_minutes=10,
                    handoff_buffer_minutes=3,
                )

            self.assertEqual(window["startDt"], "2026-09-19T02:18:54")
            self.assertEqual(window["endDt"], "2026-09-19T02:31:59")
            self.assertEqual(window["handoffBufferMinutes"], 3.0)

    def test_report_package_consolidates_confirmed_sightings_from_all_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root_dir = Path(temp) / "root-job"
            child_dir = Path(temp) / "child-job"
            root_dir.mkdir(parents=True)
            child_dir.mkdir(parents=True)
            root_frame = root_dir / "person_tracking" / "evidence" / "root_frame.jpg"
            root_crop = root_dir / "person_tracking" / "evidence" / "root_crop.jpg"
            child_frame = child_dir / "person_tracking" / "evidence" / "child_frame.jpg"
            child_crop = child_dir / "person_tracking" / "evidence" / "child_crop.jpg"
            for path in (root_frame, root_crop, child_frame, child_crop):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"artifact")

            create_case(
                root_job_dir=root_dir,
                root_job_id="root-job",
                reference_path="/reference.jpg",
                match_threshold=0.55,
                gate_distance=34.0,
                leg=CaseLeg(
                    job_id="root-job",
                    camera_name="Bldg6_FL8_Laundry",
                    start_dt="2026-09-19T02:27:00",
                    end_dt="2026-09-19T02:32:00",
                ),
                now="2026-09-19T10:00:00Z",
            )

            def add_route(state):
                state.legs.append(
                    CaseLeg(
                        job_id="child-job",
                        camera_name="19_Bldg6_FL8",
                        start_dt="2026-09-19T02:27:57",
                        end_dt="2026-09-19T02:31:02",
                    )
                )
                state.confirmed.extend(
                    [
                        ConfirmedSighting(
                            job_id="root-job",
                            segment_id="seg-001",
                            camera_name="Bldg6_FL8_Laundry",
                            start_dt="2026-09-19T02:28:02",
                            end_dt="2026-09-19T02:28:02",
                            frame_path=str(root_frame),
                            crop_path=str(root_crop),
                        ),
                        ConfirmedSighting(
                            job_id="child-job",
                            segment_id="seg-001",
                            camera_name="19_Bldg6_FL8",
                            start_dt="2026-09-19T02:30:27",
                            end_dt="2026-09-19T02:30:35",
                            frame_path=str(child_frame),
                            crop_path=str(child_crop),
                        ),
                    ]
                )

            update_case(root_dir, add_route, now="2026-09-19T10:05:00Z")

            root_job = JobState(
                job_id="root-job",
                created_at="2026-09-19T10:00:00Z",
                updated_at="2026-09-19T10:00:00Z",
                status="done",
                result={"mode": "person_tracking", "caseId": "root-job", "case": {"confirmedCount": 1}},
                base_url="http://127.0.0.1:8512/api",
                job_dir=root_dir,
            )
            child_job = JobState(
                job_id="child-job",
                created_at="2026-09-19T10:01:00Z",
                updated_at="2026-09-19T10:01:00Z",
                status="done",
                result={
                    "mode": "person_tracking",
                    "caseId": "root-job",
                    "segments": [
                        {
                            "segmentId": "seg-002",
                            "cameraName": "19_Bldg6_FL8",
                            "startDt": "2026-09-19T02:30:33",
                            "score": 0.84,
                            "isMatch": True,
                            "frameUrl": "http://example.test/frame.jpg",
                        }
                    ],
                },
                base_url="http://127.0.0.1:8512/api",
                job_dir=child_dir,
            )
            with JOBS_LOCK:
                JOBS[root_job.job_id] = root_job
                JOBS[child_job.job_id] = child_job

            with patch("innova_investigation.services.person_tracking_service._resolve_case_dirs", return_value=(root_dir, "root-job", root_dir)):
                package = build_case_report_package("root-job")
                refreshed = refresh_person_tracking_case_payload("root-job")

            self.assertEqual(package["confirmedCount"], 2)
            self.assertEqual(package["confirmedCameraCount"], 2)
            self.assertIn("Bldg6_FL8_Laundry", package["draftSpanish"])
            self.assertIn("19_Bldg6_FL8", package["draftSpanish"])
            self.assertEqual(refreshed["case"]["confirmedCount"], 2)
            self.assertEqual(len(refreshed["reportPackage"]["timeline"]), 2)
            self.assertGreaterEqual(refreshed["reportPackage"]["evidence"]["imageCount"], 4)

    def test_failed_download_retries_same_block_and_finishes_with_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp) / "retry-job"
            job = JobState(
                job_id="retry-job",
                created_at="2026-09-19T10:00:00Z",
                updated_at="2026-09-19T10:00:00Z",
                job_dir=job_dir,
            )
            with JOBS_LOCK:
                JOBS[job.job_id] = job
            params = PersonTrackingParams(
                vendor="hikvision",
                host="127.0.0.1",
                sdk_port=8000,
                username="operator",
                password="secret",
                logical_channel=1,
                start_dt=datetime(2026, 9, 19, 10, 0),
                end_dt=datetime(2026, 9, 19, 10, 10),
                chunk_minutes=10,
            )
            gallery = SimpleNamespace(
                match_threshold=0.55,
                gate_distance=34.0,
                to_payload=lambda: {"matchThreshold": 0.55},
            )

            with (
                patch(
                    "innova_investigation.services.person_tracking_service.build_gallery_from_reference",
                    return_value=(gallery, {"referencePath": "/reference.jpg"}),
                ),
                patch(
                    "innova_investigation.services.person_tracking_service._build_investigation_bridge",
                    return_value=object(),
                ),
                patch(
                    "innova_investigation.services.person_tracking_service._download_investigation_clip",
                    side_effect=RuntimeError("temporary bridge failure"),
                ) as download,
                patch("innova_investigation.services.person_tracking_service._cancelable_backoff"),
                patch("innova_investigation.services.person_tracking_service._register_case_leg"),
            ):
                run_person_tracking_job(
                    job_id=job.job_id,
                    params=params,
                    reference_image_path=Path("/reference.jpg"),
                    roi=None,
                )

            self.assertEqual(download.call_count, 3)
            self.assertEqual(job.status, "completed_with_warnings")
            self.assertEqual(job.result["summary"]["chunksFailed"], 1)
            self.assertEqual(job.result["summary"]["failedBlocks"][0]["attempts"], 3)


if __name__ == "__main__":
    unittest.main()
