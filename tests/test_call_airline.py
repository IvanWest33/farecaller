"""Tests for prompt rails, payload generation, CLI safety, redirect guards, and error handling."""

from __future__ import annotations

import datetime as dt
import io
import json
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

import farecaller.call_airline as call_airline
from farecaller.call_airline import (
    ApiClientError,
    SameOriginHttpsRedirectHandler,
    build_call_payload,
    main,
    sanitize_status_result,
)
from farecaller.config import load_brief
from farecaller.prompts import REDACTED_ACCOUNT_ID, build_task_prompt, spell_flight_number

EXAMPLE_BRIEF = Path(__file__).resolve().parent.parent / "examples" / "trip_brief.example.yaml"


def _write_real_brief(tmp_path: Path, *, allow_account_id: bool = False, record: bool = False) -> Path:
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8")
    text = text.replace("sample_brief: true", "sample_brief: false")
    text = text.replace('phone_number: "+12125550199"', 'phone_number: "+12125550299"')
    text = text.replace('preset: "alex"', 'preset: "bland-voice-real-uuid"')
    if allow_account_id:
        text = text.replace("allow_account_id: false", "allow_account_id: true")
    if record:
        text = text.replace("record: false", "record: true")
    path = tmp_path / "my_trip.local.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_spell_flight_number():
    assert spell_flight_number("NS 402") == "N S four zero two"
    assert spell_flight_number("AA109") == "A A one zero nine"


def test_payload_preserves_verified_ivr_settings_and_opt_in_recording():
    brief = load_brief(EXAMPLE_BRIEF, env={})
    payload = build_call_payload(brief, today=dt.date(2026, 10, 27))

    assert payload["phone_number"] == "+12125550199"
    assert payload["model"] == "base"
    assert payload["ivr_mode"] is True
    assert payload["wait_for_greeting"] is True
    assert payload["record"] is False
    assert payload["answered_by_enabled"] is True
    assert payload["noise_cancellation"] is True
    assert payload["temperature"] == 0.4
    assert payload["max_duration"] == 90
    assert payload["timezone"] == "America/New_York"
    assert "JFK" in payload["keywords"]
    assert "call is being recorded" not in payload["task"]

    # Legacy or counterproductive IVR fields intentionally omitted
    assert "interruption_threshold" not in payload
    assert "background_track" not in payload
    assert "first_sentence" not in payload

    # Explicit opt-in recording enables payload flag AND recording disclosure in prompt
    recorded_payload = build_call_payload(brief, today=dt.date(2026, 10, 27), record=True)
    assert recorded_payload["record"] is True
    assert "call is being recorded" in recorded_payload["task"]


def test_prompt_contains_proactive_disclosure_and_critical_field_rails():
    brief = load_brief(EXAMPLE_BRIEF, env={"ACCOUNT_ID": "SECRET-999"})
    prompt = build_task_prompt(brief, today=dt.date(2026, 10, 27))

    # Identity + today's date grounding
    assert "2026-10-27" in prompt
    assert "Alex Rivera" in prompt

    # Proactive honest AI disclosure in rules AND opening
    assert "PROACTIVE HONEST AI DISCLOSURE" in prompt
    assert "I am a virtual AI assistant calling on behalf of Alex Rivera" in prompt

    # Hold-music silence vs. immediate reply gap
    assert "TOTAL SILENCE" in prompt
    assert "reply IMMEDIATELY" in prompt

    # Bad-line recovery and 3-strike rule
    assert "Can you hear me now?" in prompt
    assert "THREE consecutive times" in prompt

    # Read-back verification + slow flight number spelling
    assert "N S four zero two" in prompt
    assert "N S four zero one" in prompt
    assert "Just to confirm" in prompt

    # Strict no-booking / no-payment rails
    assert "INFORMATION ONLY" in prompt
    assert "NEVER create a booking" in prompt

    # Strict ACCOUNT_ID guard: allow_account_id is False in example brief, so SECRET-999 must NOT appear
    assert "SECRET-999" not in prompt
    assert "NEVER enter personal IDs" in prompt


def test_prompt_includes_account_id_when_allowed_and_redacts_in_preview():
    brief = load_brief(EXAMPLE_BRIEF, env={"ACCOUNT_ID": "LOYALTY-7788"})
    allowed_brief = replace(brief, ivr=replace(brief.ivr, allow_account_id=True))

    live_prompt = build_task_prompt(allowed_brief, today=dt.date(2026, 10, 27))
    assert "LOYALTY-7788" in live_prompt

    preview_prompt = build_task_prompt(
        allowed_brief, today=dt.date(2026, 10, 27), redact_secrets=True
    )
    assert "LOYALTY-7788" not in preview_prompt
    assert REDACTED_ACCOUNT_ID in preview_prompt


def test_cli_dry_run_redacts_account_id_and_supports_record_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    brief_path = _write_real_brief(tmp_path, allow_account_id=True)
    env_path = tmp_path / ".env"
    env_path.write_text("ACCOUNT_ID=SUPER-SECRET-4455\n", encoding="utf-8")
    monkeypatch.delenv("BLAND_API_KEY", raising=False)

    exit_code = main(
        [
            "--brief",
            str(brief_path),
            "--env-file",
            str(env_path),
            "--dry-run",
            "--record",
            "--now",
            "2026-10-27T14:00:00-04:00",
        ]
    )
    assert exit_code == 0
    raw_out = capsys.readouterr().out
    assert "SUPER-SECRET-4455" not in raw_out
    assert REDACTED_ACCOUNT_ID in raw_out

    out = json.loads(raw_out)
    assert out["mode"] == "dry_run"
    assert out["office_hours_open"] is True
    assert out["payload"]["record"] is True
    assert "call is being recorded" in out["payload"]["task"]


def test_cli_dry_run_works_on_sample_brief_without_api_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("BLAND_API_KEY", raising=False)
    exit_code = main(
        [
            "--brief",
            str(EXAMPLE_BRIEF),
            "--env-file",
            str(tmp_path / "missing.env"),
            "--dry-run",
            "--now",
            "2026-10-27T14:00:00-04:00",
        ]
    )
    assert exit_code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry_run"
    assert out["office_hours_open"] is True
    assert out["payload"]["ivr_mode"] is True
    assert out["payload"]["record"] is False
    assert out["payload"]["temperature"] == 0.4


def test_cli_clears_inherited_shell_env_by_default_and_honors_allow_shell_env(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    brief_path = _write_real_brief(tmp_path)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")

    monkeypatch.setenv("BLAND_API_KEY", "shell-key-123")
    monkeypatch.setenv("TARGET_PHONE", "+12125550333")

    # Without --allow-shell-env, inherited TARGET_PHONE must NOT override brief phone_number
    code = main(
        [
            "--brief",
            str(brief_path),
            "--env-file",
            str(empty_env),
            "--dry-run",
            "--now",
            "2026-10-27T14:00:00-04:00",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["payload"]["phone_number"] == "+12125550299"

    # Without --allow-shell-env, inherited BLAND_API_KEY is cleared so --status fails cleanly
    monkeypatch.setenv("BLAND_API_KEY", "shell-key-123")
    code_status = main(["--status", "call-123", "--env-file", str(empty_env)])
    assert code_status == 1
    assert "BLAND_API_KEY" in capsys.readouterr().err

    # With --allow-shell-env, inherited TARGET_PHONE is used
    monkeypatch.setenv("TARGET_PHONE", "+12125550333")
    code_opt_in = main(
        [
            "--brief",
            str(brief_path),
            "--env-file",
            str(empty_env),
            "--allow-shell-env",
            "--dry-run",
            "--now",
            "2026-10-27T14:00:00-04:00",
        ]
    )
    assert code_opt_in == 0
    out_opt_in = json.loads(capsys.readouterr().out)
    assert out_opt_in["payload"]["phone_number"] == "+12125550333"


def test_cli_rejects_dry_run_and_status_together(capsys: pytest.CaptureFixture[str]):
    code = main(["--dry-run", "--status", "call-123"])
    assert code == 2
    assert "mutually exclusive" in capsys.readouterr().err


def test_cli_rejects_now_on_live_call_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    brief_path = _write_real_brief(tmp_path)
    code_live = main(["--brief", str(brief_path), "--now", "2026-10-27T14:00:00-04:00"])
    assert code_live == 2
    assert "--now can only be used with --dry-run" in capsys.readouterr().err

    code_status = main(["--status", "call-123", "--now", "2026-10-27T14:00:00-04:00"])
    assert code_status == 2
    assert "--now can only be used with --dry-run" in capsys.readouterr().err


def test_cli_rejects_sample_brief_on_live_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=real-key\n", encoding="utf-8")

    code = main(
        [
            "--brief",
            str(EXAMPLE_BRIEF),
            "--env-file",
            str(env_file),
            "--force",
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "sample_brief" in err
    assert "555-01xx" in err
    assert "placeholder voice" in err


def test_cli_blocks_live_call_outside_office_hours(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    brief_path = _write_real_brief(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=real-key\n", encoding="utf-8")

    monkeypatch.setattr(
        "farecaller.config.OfficeHours.is_open",
        lambda self, now=None: (False, "CLOSED (Tue 21:30 America/New_York)"),
    )
    exit_code = main(["--brief", str(brief_path), "--env-file", str(env_file)])
    assert exit_code == 2
    assert "outside configured office hours" in capsys.readouterr().err


def test_cli_status_prints_safe_metadata_by_default_and_transcript_only_on_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=real-key\n", encoding="utf-8")

    full_response = {
        "call_id": "call-abc",
        "status": "completed",
        "completed": True,
        "call_length": 4.2,
        "answered_by": "human",
        "recording_url": "https://recordings.example/private.mp3",
        "concatenated_transcript": "Agent: Hello, private caller info.",
        "summary": "Private summary.",
    }
    monkeypatch.setattr(call_airline, "get_json", lambda path, api_key: full_response)

    code_safe = main(["--status", "call-abc", "--env-file", str(env_file)])
    assert code_safe == 0
    safe_out = json.loads(capsys.readouterr().out)
    assert safe_out == {
        "call_id": "call-abc",
        "status": "completed",
        "completed": True,
        "call_length": 4.2,
        "answered_by": "human",
    }
    assert "recording_url" not in safe_out
    assert "concatenated_transcript" not in safe_out

    code_full = main(
        ["--status", "call-abc", "--include-transcript", "--env-file", str(env_file)]
    )
    assert code_full == 0
    full_out = json.loads(capsys.readouterr().out)
    assert full_out["recording_url"] == "https://recordings.example/private.mp3"
    assert full_out["concatenated_transcript"] == "Agent: Hello, private caller info."

    assert sanitize_status_result(full_response, include_transcript=False) == safe_out


def test_cli_requires_non_empty_call_id_on_live_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    brief_path = _write_real_brief(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=real-key\n", encoding="utf-8")

    monkeypatch.setattr(
        "farecaller.config.OfficeHours.is_open",
        lambda self, now=None: (True, "OPEN (Tue 14:00 America/New_York)"),
    )
    monkeypatch.setattr(call_airline, "post_json", lambda path, payload, api_key: {"status": "ok"})

    code_missing = main(["--brief", str(brief_path), "--env-file", str(env_file)])
    assert code_missing == 1
    assert "call_id" in capsys.readouterr().err

    monkeypatch.setattr(
        call_airline, "post_json", lambda path, payload, api_key: {"call_id": "   "}
    )
    code_blank = main(["--brief", str(brief_path), "--env-file", str(env_file)])
    assert code_blank == 1
    assert "call_id" in capsys.readouterr().err

    monkeypatch.setattr(
        call_airline,
        "post_json",
        lambda path, payload, api_key: {"call_id": "call-999", "status": "queued"},
    )
    code_ok = main(["--brief", str(brief_path), "--env-file", str(env_file)])
    assert code_ok == 0
    assert "call-999" in capsys.readouterr().out


def test_cli_handles_api_errors_cleanly_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=real-key\n", encoding="utf-8")

    def boom(path: str, api_key: str) -> dict:
        raise ApiClientError("HTTP 502 from api.bland.ai: Bad Gateway")

    monkeypatch.setattr(call_airline, "get_json", boom)
    code = main(["--status", "call-abc", "--env-file", str(env_file)])
    assert code == 1
    err = capsys.readouterr().err
    assert "HTTP 502" in err
    assert "Traceback" not in err


def test_redirect_handler_allows_same_origin_and_blocks_cross_origin_or_downgrade():
    handler = SameOriginHttpsRedirectHandler()
    req = urllib.request.Request("https://api.bland.ai/v1/calls", method="GET")

    # Same-origin HTTPS redirect is allowed
    redirected = handler.redirect_request(
        req, io.BytesIO(), 302, "Found", {}, "https://api.bland.ai/v1/calls/redirected"
    )
    assert redirected is not None
    assert redirected.full_url == "https://api.bland.ai/v1/calls/redirected"

    # Relative path on same origin is allowed
    rel = handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "/v1/calls/next")
    assert rel is not None
    assert rel.full_url == "https://api.bland.ai/v1/calls/next"

    # HTTP downgrade is blocked
    with pytest.raises(urllib.error.HTTPError, match="Blocked redirect"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "http://api.bland.ai/v1/calls"
        )

    # Cross-origin host is blocked
    with pytest.raises(urllib.error.HTTPError, match="Blocked redirect"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "https://attacker.example/steal"
        )

    # Non-443 port is blocked
    with pytest.raises(urllib.error.HTTPError, match="Blocked redirect"):
        handler.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "https://api.bland.ai:8443/v1/calls"
        )


def test_cli_lists_voices_and_presets(capsys: pytest.CaptureFixture[str]):
    assert main(["--voices"]) == 0
    assert "alex" in capsys.readouterr().out

    assert main(["--presets"]) == 0
    assert "two_level_ivr" in capsys.readouterr().out


def test_open_json_handles_network_and_json_decode_errors(monkeypatch: pytest.MonkeyPatch):
    class FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self) -> "FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self._body

    class FakeOpener:
        def __init__(self, behavior):
            self._behavior = behavior

        def open(self, req, timeout=30):
            return self._behavior(req, timeout)

    # Invalid JSON raises ApiClientError
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: FakeOpener(lambda req, timeout: FakeResp(b"not-json")),
    )
    with pytest.raises(ApiClientError, match="Invalid JSON"):
        call_airline.get_json("/v1/calls/test", "key")

    # Non-object JSON raises ApiClientError
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: FakeOpener(lambda req, timeout: FakeResp(b'["list"]')),
    )
    with pytest.raises(ApiClientError, match="expected object"):
        call_airline.get_json("/v1/calls/test", "key")

    # URLError raises ApiClientError
    def raise_url_error(req, timeout):
        raise urllib.error.URLError("DNS lookup failed")

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: FakeOpener(raise_url_error),
    )
    with pytest.raises(ApiClientError, match="Network error"):
        call_airline.get_json("/v1/calls/test", "key")


def test_sanitize_status_drops_nested_objects():
    raw = {
        "call_id": "abc-123",
        "status": {"nested": "transcript leak"},
        "completed": True,
        "call_length": 1.2,
        "answered_by": ["nested"],
        "concatenated_transcript": "secret",
    }
    safe = call_airline.sanitize_status_result(raw, include_transcript=False)
    assert safe["call_id"] == "abc-123"
    assert safe["status"] is None
    assert safe["answered_by"] is None
    assert "concatenated_transcript" not in safe


def test_live_call_rejects_malformed_provider_call_id(tmp_path, monkeypatch, capsys):
    brief = _write_real_brief(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=sk-real-test-key\n", encoding="utf-8")
    monkeypatch.setattr("farecaller.config.OfficeHours.is_open", lambda self, now=None: (True, "OPEN"))
    monkeypatch.setattr(call_airline, "post_json", lambda *a, **kw: {"call_id": "../bad/id"})
    rc = call_airline.main(["--brief", str(brief), "--env-file", str(env_file)])
    assert rc == 1
    assert "invalid call_id" in capsys.readouterr().err.lower()
