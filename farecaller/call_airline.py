"""CLI and Bland.ai REST client for placing verified airline policy calls."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from .config import (
    AIRLINE_PRESETS,
    VOICE_PRESETS,
    TripBrief,
    load_brief,
    load_local_env,
    validate_live_call,
)
from .prompts import build_summary_prompt, build_task_prompt

API_BASE = "https://api.bland.ai"
ALLOWED_API_SCHEME = "https"
ALLOWED_API_HOST = "api.bland.ai"
PLACEHOLDER_API_KEYS = frozenset({"your_bland_api_key_here"})

# Bland's edge sits behind Cloudflare, which returns 403 to default Python urllib User-Agent.
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
ENV_KEYS = {"BLAND_API_KEY", "TARGET_PHONE", "CALLER_NAME", "BLAND_VOICE", "ACCOUNT_ID"}
SAFE_STATUS_FIELDS = ("call_id", "status", "completed", "call_length", "answered_by")


class ApiClientError(RuntimeError):
    """Raised when an outbound Bland.ai HTTP request or JSON decode fails."""


class SameOriginHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow HTTP redirects only within the strict https://api.bland.ai origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlparse(resolved)
        try:
            port = parsed.port
        except ValueError as exc:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Blocked redirect with malformed port: {resolved}",
                headers,
                fp,
            ) from exc

        if (
            parsed.scheme.lower() != ALLOWED_API_SCHEME
            or (parsed.hostname or "").lower() != ALLOWED_API_HOST
            or port not in (None, 443)
        ):
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Blocked redirect to disallowed origin: {parsed.scheme}://{parsed.netloc}",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def build_call_payload(
    brief: TripBrief,
    *,
    today: dt.date | None = None,
    record: bool | None = None,
    redact_secrets: bool = False,
) -> dict[str, Any]:
    """Build the Bland.ai /v1/calls payload with all verified IVR field settings.

    Intentionally omitted:
    - interruption_threshold: legacy setting; adaptive resumption is automatic.
    - background_track: keep the audio line quiet for ASR accuracy.
    - first_sentence: counterproductive behind an automated IVR menu.
    """
    effective_record = brief.record if record is None else record
    if not isinstance(effective_record, bool):
        raise ValueError(f"record must be a literal bool, got {effective_record!r}")

    effective_brief = (
        brief if effective_record == brief.record else replace(brief, record=effective_record)
    )

    payload: dict[str, Any] = {
        "phone_number": effective_brief.phone_number,
        "task": build_task_prompt(effective_brief, today=today, redact_secrets=redact_secrets),
        "language": effective_brief.language,
        "voice": effective_brief.voice_id,
        "model": "base",  # base (not turbo) navigates DTMF/IVR menus reliably
        "ivr_mode": True,
        "wait_for_greeting": True,
        "record": effective_record,
        "max_duration": effective_brief.max_duration_minutes,
        "answered_by_enabled": True,
        "noise_cancellation": True,
        "temperature": effective_brief.temperature,
        "timezone": effective_brief.office_hours.timezone,
        "summary_prompt": build_summary_prompt(effective_brief),
    }
    if effective_brief.keywords:
        payload["keywords"] = list(effective_brief.keywords)
    return payload


def sanitize_status_result(
    result: dict[str, Any],
    *,
    include_transcript: bool = False,
) -> dict[str, Any]:
    """Return safe scalar summary metadata by default; require opt-in for transcripts and recordings."""
    if include_transcript:
        return result
    safe: dict[str, Any] = {}
    for key in SAFE_STATUS_FIELDS:
        val = result.get(key)
        safe[key] = val if isinstance(val, (str, int, float, bool)) or val is None else None
    return safe


def _open_json(req: urllib.request.Request, *, timeout: int = 30) -> dict[str, Any]:
    opener = urllib.request.build_opener(SameOriginHttpsRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        raise ApiClientError(f"HTTP {exc.code} from {ALLOWED_API_HOST}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise ApiClientError(f"Network error contacting {ALLOWED_API_HOST}: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise ApiClientError(f"Network error contacting {ALLOWED_API_HOST}: {exc}") from exc

    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiClientError(f"Invalid JSON response from {ALLOWED_API_HOST}: {exc}") from exc

    if not isinstance(decoded, dict):
        raise ApiClientError(f"Unexpected JSON payload from {ALLOWED_API_HOST}: expected object")
    return decoded


def post_json(path: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        API_BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": api_key,
            "Content-Type": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
        },
        method="POST",
    )
    return _open_json(req)


def get_json(path: str, api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        API_BASE + path,
        headers={
            "Authorization": api_key,
            "User-Agent": BROWSER_USER_AGENT,
        },
        method="GET",
    )
    return _open_json(req)


def _validate_call_id_arg(call_id: str) -> str:
    cleaned = call_id.strip()
    if (
        not cleaned
        or any(ch.isspace() for ch in cleaned)
        or "/" in cleaned
        or "\\" in cleaned
        or "?" in cleaned
        or "#" in cleaned
        or ".." in cleaned
    ):
        raise ValueError(f"Invalid call ID: {call_id!r}")
    return cleaned


def _get_api_key() -> str:
    api_key = os.environ.get("BLAND_API_KEY", "").strip()
    if not api_key or api_key.lower() in PLACEHOLDER_API_KEYS:
        return ""
    return api_key


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="farecaller",
        description="Outbound airline IVR voice caller for pre-booking fare and policy rules.",
    )
    parser.add_argument(
        "--brief",
        default="examples/trip_brief.example.yaml",
        help="Path to the YAML trip brief (default: examples/trip_brief.example.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate brief, check office hours, and print redacted API payload without dialing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Dial even if the airline call center appears closed based on configured office hours.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Opt in to call recording (disabled by default; proactively disclosed in the call opening).",
    )
    parser.add_argument(
        "--status",
        metavar="CALL_ID",
        help="Fetch safe call status metadata for an existing Bland call ID.",
    )
    parser.add_argument(
        "--include-transcript",
        action="store_true",
        help="Include transcript, summary, and recording URL in --status output (omitted by default).",
    )
    parser.add_argument(
        "--allow-shell-env",
        action="store_true",
        help="Opt in to inheriting shell env vars (BLAND_API_KEY, TARGET_PHONE, etc.) missing from --env-file.",
    )
    parser.add_argument(
        "--voices",
        action="store_true",
        help="List built-in voice presets and exit.",
    )
    parser.add_argument(
        "--presets",
        action="store_true",
        help="List built-in airline IVR presets and exit.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to local .env file (default: .env in current working directory).",
    )
    parser.add_argument(
        "--now",
        help="Optional ISO-8601 timestamp for deterministic --dry-run office-hours checks only.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.voices:
        for key, info in VOICE_PRESETS.items():
            print(f"{key:10s} name={info['agent_name']:8s} id={info['voice_id']}  ({info['description']})")
        return 0

    if args.presets:
        for key, info in AIRLINE_PRESETS.items():
            print(f"{key:20s} {info['description']}")
        return 0

    if args.dry_run and args.status:
        print("Error: --dry-run and --status are mutually exclusive.", file=sys.stderr)
        return 2

    if args.now and not args.dry_run:
        print(
            "Error: --now can only be used with --dry-run (live calls must use the real current time).",
            file=sys.stderr,
        )
        return 2

    if args.include_transcript and not args.status:
        print("Error: --include-transcript can only be used with --status.", file=sys.stderr)
        return 2

    load_local_env(
        Path(args.env_file),
        allowed_keys=ENV_KEYS,
        override=True,
        clear_inherited=not args.allow_shell_env,
    )

    if args.status:
        try:
            call_id = _validate_call_id_arg(args.status)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        api_key = _get_api_key()
        if not api_key:
            print(
                "Error: BLAND_API_KEY is required in --env-file (or pass --allow-shell-env) to poll call status.",
                file=sys.stderr,
            )
            return 1

        try:
            encoded_id = urllib.parse.quote(call_id, safe="")
            result = get_json(f"/v1/calls/{encoded_id}", api_key)
        except ApiClientError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        filtered = sanitize_status_result(result, include_transcript=args.include_transcript)
        print(json.dumps(filtered, indent=2, ensure_ascii=False))
        return 0

    try:
        brief = load_brief(args.brief)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Error loading brief: {exc}", file=sys.stderr)
        return 2

    if args.record:
        brief = replace(brief, record=True)

    if args.dry_run:
        try:
            now = dt.datetime.fromisoformat(args.now) if args.now else None
        except ValueError as exc:
            print(f"Error: invalid --now timestamp {args.now!r}: {exc}", file=sys.stderr)
            return 2

        is_open, hours_status = brief.office_hours.is_open(now)
        payload = build_call_payload(
            brief,
            today=now.date() if now else None,
            redact_secrets=True,
        )
        output = {
            "mode": "dry_run",
            "airline": brief.airline_name,
            "office_hours_open": is_open,
            "office_hours_status": hours_status,
            "payload": payload,
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    try:
        validate_live_call(brief)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    is_open, hours_status = brief.office_hours.is_open(None)
    if not is_open and not args.force:
        print(
            f"Refusing to dial {brief.airline_name} outside configured office hours: {hours_status}\n"
            "Pass --force to override, or --dry-run to inspect the payload.",
            file=sys.stderr,
        )
        return 2

    api_key = _get_api_key()
    if not api_key:
        print(
            "Error: BLAND_API_KEY is missing or placeholder. Copy .env.example to .env and set "
            "BLAND_API_KEY, pass --allow-shell-env to inherit shell credentials, or run with --dry-run.",
            file=sys.stderr,
        )
        return 1

    payload = build_call_payload(brief, today=None, redact_secrets=False)
    print(f"Dialing {brief.airline_name} ({payload['phone_number']}) [info only] | {hours_status}")
    try:
        res = post_json("/v1/calls", payload, api_key)
    except ApiClientError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    raw_call_id = res.get("call_id")
    if not isinstance(raw_call_id, str):
        print(
            "Error: Bland API response did not return a valid call_id; call status is unknown.",
            file=sys.stderr,
        )
        return 1
    try:
        call_id = _validate_call_id_arg(raw_call_id)
    except ValueError as exc:
        print(f"Error: Bland API response returned an invalid call_id ({exc}); call status is unknown.", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nCall queued. Poll status with:\n  python3 -m farecaller.call_airline --status {call_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
