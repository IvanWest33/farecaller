"""Configuration loader, airline IVR presets, isolated env loader, and office-hours guard."""

from __future__ import annotations

import datetime as dt
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

WEEKDAY_MAP = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}

# Built-in dry-run voice presets. Set voice.voice_id or BLAND_VOICE to a real provider voice ID
# before placing live calls.
VOICE_PRESETS: dict[str, dict[str, str]] = {
    "alex": {
        "voice_id": "voice-en-alex-default",
        "agent_name": "Alex",
        "description": "English neutral assistant voice (placeholder ID for dry-run; override via BLAND_VOICE or voice.voice_id for live calls)",
    },
    "sam": {
        "voice_id": "voice-en-sam-default",
        "agent_name": "Sam",
        "description": "English clear conversational voice (placeholder ID for dry-run; override via BLAND_VOICE or voice.voice_id for live calls)",
    },
    "clara": {
        "voice_id": "voice-en-clara-default",
        "agent_name": "Clara",
        "description": "Multilingual English/Spanish/Portuguese voice (placeholder ID for dry-run; override via BLAND_VOICE or voice.voice_id for live calls)",
    },
}
DEFAULT_VOICE_PRESET = "alex"
PLACEHOLDER_VOICE_IDS: frozenset[str] = frozenset(
    {info["voice_id"].lower() for info in VOICE_PRESETS.values()}
    | {"your_bland_voice_id_here"}
)

# Generic airline call-center IVR presets reflecting common real-world phone trees.
# No preset ever enables account-ID sharing implicitly.
AIRLINE_PRESETS: dict[str, dict[str, Any]] = {
    "two_level_ivr": {
        "description": "Two-level DTMF menu (language then direct customer). Never enters personal IDs unless explicitly enabled.",
        "language": "en-US",
        "timezone": "America/New_York",
        "office_hours": {
            "days": ["mon", "tue", "wed", "thu", "fri"],
            "open": "09:00",
            "close": "20:00",
        },
        "ivr": {
            "steps": [
                "Select the configured call language in the first menu.",
                "Select direct reservations / fare rules in the second menu.",
            ],
            "dtmf_sequence": "1,2",
            "spoken_reason": "pre-booking fare rules and seat policy inquiry",
            "allow_account_id": False,
        },
        "temperature": 0.4,
        "max_duration_minutes": 90,
    },
    "loyalty_award_desk": {
        "description": "Multi-step loyalty desk IVR with virtual-assistant escalation. Account-ID entry stays off unless explicitly enabled.",
        "language": "en-US",
        "timezone": "America/New_York",
        "office_hours": {
            "days": ["mon", "tue", "wed", "thu", "fri", "sat"],
            "open": "08:00",
            "close": "21:00",
        },
        "ivr": {
            "steps": [
                "Navigate the menu options for partner award redemptions (e.g., 2, then 3, then 1).",
                "If a virtual assistant answers, ask for a human agent at the partner award desk.",
            ],
            "dtmf_sequence": "2,3,1",
            "spoken_reason": "partner airline award table inquiry",
            "allow_account_id": False,
        },
        "temperature": 0.4,
        "max_duration_minutes": 60,
    },
    "direct_queue": {
        "description": "Spoken-intent IVR queue with no DTMF tree.",
        "language": "en-US",
        "timezone": "UTC",
        "office_hours": {
            "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            "open": "00:00",
            "close": "23:59",
        },
        "ivr": {
            "steps": [
                "State the inquiry topic clearly and ask for a reservations agent.",
            ],
            "dtmf_sequence": "",
            "spoken_reason": "pre-booking ticket policy inquiry",
            "allow_account_id": False,
        },
        "temperature": 0.4,
        "max_duration_minutes": 60,
    },
}


def load_local_env(
    env_path: Path,
    allowed_keys: set[str] | None = None,
    *,
    override: bool = True,
    clear_inherited: bool = True,
) -> dict[str, str]:
    """Load a local .env file without silently billing calls to an inherited shell account.

    By default (clear_inherited=True), existing environment values for allowed_keys are cleared
    before reading env_path so missing .env entries never silently fall back to shell credentials
    or dial targets.
    """
    if clear_inherited and allowed_keys:
        for key in allowed_keys:
            os.environ.pop(key, None)

    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if allowed_keys is not None and key not in allowed_keys:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def is_reserved_sample_phone(phone_number: str) -> bool:
    """Return True if phone_number is a NANPA 555-01xx fictional/reserved sample number."""
    digits = re.sub(r"\D", "", phone_number or "")
    if len(digits) == 11 and digits.startswith("1"):
        national = digits[1:]
    elif len(digits) == 10:
        national = digits
    else:
        return False
    return national[3:8] == "55501"


def is_placeholder_voice(voice_id: str) -> bool:
    """Return True if voice_id is empty or a built-in dry-run placeholder voice ID."""
    normalized = (voice_id or "").strip().lower()
    if not normalized:
        return True
    if normalized in PLACEHOLDER_VOICE_IDS:
        return True
    return normalized.startswith("voice-en-") and normalized.endswith("-default")


def _parse_hhmm(value: str) -> dt.time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time format, got {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    return dt.time(hour=hour, minute=minute)


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a literal boolean (true or false), got {value!r}")
    return value


@dataclass(frozen=True)
class OfficeHours:
    """Call-center operating window in a specific IANA timezone."""

    days: tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri")
    open_time: str = "09:00"
    close_time: str = "20:00"
    timezone: str = "America/New_York"

    def __post_init__(self) -> None:
        for day in self.days:
            if day.lower() not in WEEKDAY_MAP:
                raise ValueError(f"Invalid weekday {day!r}; expected one of {sorted(WEEKDAY_MAP)}")
        start = _parse_hhmm(self.open_time)
        end = _parse_hhmm(self.close_time)
        if end <= start:
            raise ValueError(f"close_time ({self.close_time}) must be after open_time ({self.open_time})")
        ZoneInfo(self.timezone)

    def is_open(self, now: dt.datetime | None = None) -> tuple[bool, str]:
        """Return (is_open, human_readable_status) for the given timestamp."""
        tz = ZoneInfo(self.timezone)
        if now is None:
            local_now = dt.datetime.now(tz)
        elif now.tzinfo is None:
            local_now = now.replace(tzinfo=tz)
        else:
            local_now = now.astimezone(tz)

        allowed_weekdays = {WEEKDAY_MAP[d.lower()] for d in self.days}
        start = _parse_hhmm(self.open_time)
        end = _parse_hhmm(self.close_time)
        current_time = local_now.time().replace(second=0, microsecond=0)
        day_label = local_now.strftime("%a")
        time_label = local_now.strftime("%H:%M")
        window_label = f"{",".join(self.days)} {self.open_time}-{self.close_time} {self.timezone}"

        if local_now.weekday() in allowed_weekdays and start <= current_time < end:
            return True, f"OPEN ({day_label} {time_label} {self.timezone}; window {window_label})"
        return False, f"CLOSED ({day_label} {time_label} {self.timezone}; window {window_label})"


@dataclass(frozen=True)
class FlightLeg:
    flight_number: str
    route: str
    date: str
    alt_date: str | None = None


@dataclass(frozen=True)
class CallQuestion:
    topic: str
    prompt: str
    priority: str = "required"
    follow_up: str | None = None


@dataclass(frozen=True)
class IvrConfig:
    steps: tuple[str, ...] = ()
    dtmf_sequence: str = ""
    spoken_reason: str = "pre-booking fare rules inquiry"
    allow_account_id: bool = False

    def __post_init__(self) -> None:
        _require_bool(self.allow_account_id, "airline.ivr.allow_account_id")


@dataclass(frozen=True)
class TripBrief:
    """Structured call brief loaded from YAML plus airline preset defaults."""

    caller_name: str
    airline_name: str
    phone_number: str
    language: str
    office_hours: OfficeHours
    ivr: IvrConfig
    voice_id: str
    agent_name: str
    temperature: float
    max_duration_minutes: int
    cabin: str
    party_summary: str
    outbound: FlightLeg
    return_leg: FlightLeg
    web_benchmark: str = ""
    already_known: tuple[str, ...] = ()
    canned_answers: dict[str, str] = field(default_factory=dict)
    questions: tuple[CallQuestion, ...] = ()
    keywords: tuple[str, ...] = ()
    account_id: str = ""
    prior_call_reference: str = ""
    decision_spec: dict[str, Any] | None = None
    record: bool = False
    sample_brief: bool = False

    def __post_init__(self) -> None:
        _require_bool(self.record, "record")
        _require_bool(self.sample_brief, "sample_brief")


def validate_live_call(brief: TripBrief) -> None:
    """Reject sample briefs, reserved 555-01xx sample numbers, and placeholder voice IDs for live calls."""
    issues: list[str] = []
    if brief.sample_brief:
        issues.append(
            "brief is marked sample_brief: true (copy to my_trip.local.yaml and remove sample_brief)"
        )
    if is_reserved_sample_phone(brief.phone_number):
        issues.append(
            f"phone_number {brief.phone_number!r} is a reserved NANPA 555-01xx sample number (configure a real dial target)"
        )
    if is_placeholder_voice(brief.voice_id):
        issues.append(
            f"voice_id {brief.voice_id!r} is a placeholder voice preset (configure a supported Bland voice ID via voice.voice_id or BLAND_VOICE)"
        )
    if issues:
        raise ValueError(
            "Refusing to place a live call with sample/placeholder settings: "
            + "; ".join(issues)
            + ". Use --dry-run to inspect sample briefs."
        )


def resolve_voice(voice_value: str | None) -> tuple[str, str]:
    """Resolve a voice preset key or raw provider voice ID to (voice_id, agent_name)."""
    key = (voice_value or DEFAULT_VOICE_PRESET).strip()
    preset = VOICE_PRESETS.get(key.lower())
    if preset:
        return preset["voice_id"], preset["agent_name"]
    return key, "Alex"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        elif v is not None:
            merged[k] = v
    return merged



class _StrictBoolSafeLoader(yaml.SafeLoader):
    """YAML 1.2 boolean resolver: only true/false parse as bool (never yes/no/on/off)."""


_STRICT_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
for _first_char, _resolvers in list(_StrictBoolSafeLoader.yaml_implicit_resolvers.items()):
    _StrictBoolSafeLoader.yaml_implicit_resolvers[_first_char] = [
        (tag, regex) for tag, regex in _resolvers if tag != "tag:yaml.org,2002:bool"
    ]
for _ch in ("t", "T", "f", "F"):
    _StrictBoolSafeLoader.add_implicit_resolver("tag:yaml.org,2002:bool", _STRICT_BOOL_RE, [_ch])


def load_brief(path: str | Path, env: dict[str, str] | None = None) -> TripBrief:
    """Load and validate a YAML trip brief, applying preset defaults and env overrides."""
    environ = env if env is not None else dict(os.environ)
    brief_path = Path(path)
    raw = yaml.load(brief_path.read_text(encoding="utf-8"), Loader=_StrictBoolSafeLoader)
    if not isinstance(raw, dict):
        raise ValueError(f"Brief file {brief_path} must contain a YAML mapping")

    sample_brief = _require_bool(raw.get("sample_brief", False), "sample_brief")

    airline_raw = raw.get("airline") or {}
    if not isinstance(airline_raw, dict):
        raise ValueError("airline must be a YAML mapping")
    preset_name = airline_raw.get("preset")
    preset_defaults: dict[str, Any] = {}
    if preset_name:
        if preset_name not in AIRLINE_PRESETS:
            raise ValueError(
                f"Unknown airline preset {preset_name!r}; available: {sorted(AIRLINE_PRESETS)}"
            )
        preset_defaults = AIRLINE_PRESETS[preset_name]

    raw_airline_ivr = airline_raw.get("ivr")
    if raw_airline_ivr is not None:
        if not isinstance(raw_airline_ivr, dict):
            raise ValueError("airline.ivr must be a YAML mapping")
        if "allow_account_id" in raw_airline_ivr:
            _require_bool(raw_airline_ivr["allow_account_id"], "airline.ivr.allow_account_id")

    merged_airline = _deep_merge(preset_defaults, airline_raw)

    caller_raw = raw.get("caller") or {}
    if not isinstance(caller_raw, dict):
        raise ValueError("caller must be a YAML mapping")
    if "account_id_env" in caller_raw:
        raise ValueError(
            "caller.account_id_env is not supported; account IDs are read exclusively from the ACCOUNT_ID environment variable"
        )
    caller_name = (environ.get("CALLER_NAME") or caller_raw.get("name") or "").strip()
    if not caller_name:
        raise ValueError("caller.name (or CALLER_NAME env var) is required")

    phone_number = (environ.get("TARGET_PHONE") or merged_airline.get("phone_number") or "").strip()
    if not phone_number:
        raise ValueError("airline.phone_number (or TARGET_PHONE env var) is required")

    oh_raw = merged_airline.get("office_hours") or {}
    timezone = merged_airline.get("timezone") or oh_raw.get("timezone") or "UTC"
    office_hours = OfficeHours(
        days=tuple(oh_raw.get("days") or ("mon", "tue", "wed", "thu", "fri")),
        open_time=str(oh_raw.get("open") or "09:00"),
        close_time=str(oh_raw.get("close") or "20:00"),
        timezone=str(timezone),
    )

    ivr_raw = merged_airline.get("ivr") or {}
    if not isinstance(ivr_raw, dict):
        raise ValueError("airline.ivr must be a YAML mapping")
    raw_allow_account_id = ivr_raw.get("allow_account_id", False)
    allow_account_id = _require_bool(raw_allow_account_id, "airline.ivr.allow_account_id")
    ivr = IvrConfig(
        steps=tuple(str(s) for s in (ivr_raw.get("steps") or ())),
        dtmf_sequence=str(ivr_raw.get("dtmf_sequence") or ""),
        spoken_reason=str(ivr_raw.get("spoken_reason") or "pre-booking fare rules inquiry"),
        allow_account_id=allow_account_id,
    )

    voice_raw = raw.get("voice") or {}
    if not isinstance(voice_raw, dict):
        raise ValueError("voice must be a YAML mapping")

    top_record = raw.get("record")
    voice_record = voice_raw.get("record")
    if top_record is not None:
        _require_bool(top_record, "record")
    if voice_record is not None:
        _require_bool(voice_record, "voice.record")
    if top_record is not None and voice_record is not None and top_record != voice_record:
        raise ValueError("Conflicting values for record and voice.record")
    record = top_record if top_record is not None else (voice_record if voice_record is not None else False)

    voice_setting = (
        environ.get("BLAND_VOICE")
        or voice_raw.get("voice_id")
        or voice_raw.get("preset")
        or DEFAULT_VOICE_PRESET
    )
    voice_id, default_agent_name = resolve_voice(voice_setting)
    agent_name = str(voice_raw.get("agent_name") or default_agent_name)

    raw_temp = voice_raw.get("temperature", merged_airline.get("temperature", 0.4))
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        raise ValueError(f"voice.temperature must be a number between 0.0 and 1.0, got {raw_temp!r}")
    temperature = float(raw_temp)
    if not math.isfinite(temperature) or not 0.0 <= temperature <= 1.0:
        raise ValueError(f"voice.temperature must be between 0.0 and 1.0, got {temperature}")

    raw_max_duration = voice_raw.get(
        "max_duration_minutes", merged_airline.get("max_duration_minutes", 90)
    )
    if isinstance(raw_max_duration, bool) or not isinstance(raw_max_duration, int) or raw_max_duration <= 0:
        raise ValueError(f"voice.max_duration_minutes must be a positive integer, got {raw_max_duration!r}")
    max_duration = raw_max_duration

    trip_raw = raw.get("trip") or {}
    outbound_raw = trip_raw.get("outbound") or {}
    return_raw = trip_raw.get("return") or {}
    for label, leg_raw in (("trip.outbound", outbound_raw), ("trip.return", return_raw)):
        for required_key in ("flight_number", "route", "date"):
            if not leg_raw.get(required_key):
                raise ValueError(f"{label}.{required_key} is required")

    outbound = FlightLeg(
        flight_number=str(outbound_raw["flight_number"]),
        route=str(outbound_raw["route"]),
        date=str(outbound_raw["date"]),
        alt_date=str(outbound_raw["alt_date"]) if outbound_raw.get("alt_date") else None,
    )
    return_leg = FlightLeg(
        flight_number=str(return_raw["flight_number"]),
        route=str(return_raw["route"]),
        date=str(return_raw["date"]),
        alt_date=str(return_raw["alt_date"]) if return_raw.get("alt_date") else None,
    )

    questions_raw = raw.get("questions") or []
    if not questions_raw:
        raise ValueError("At least one question is required in brief.questions")
    questions = tuple(
        CallQuestion(
            topic=str(q.get("topic") or f"Question {idx}"),
            prompt=str(q["prompt"]),
            priority=str(q.get("priority") or "required").lower(),
            follow_up=str(q["follow_up"]) if q.get("follow_up") else None,
        )
        for idx, q in enumerate(questions_raw, start=1)
    )

    # Read account ID exclusively from the dedicated ACCOUNT_ID environment variable.
    account_id = environ.get("ACCOUNT_ID", "").strip()

    keywords = tuple(str(k) for k in (raw.get("keywords") or ()))
    canned = {str(k): str(v) for k, v in (trip_raw.get("canned_answers") or {}).items()}
    already_known = tuple(str(item) for item in (trip_raw.get("already_known") or ()))

    return TripBrief(
        caller_name=caller_name,
        airline_name=str(merged_airline.get("name") or "Airline Reservations"),
        phone_number=phone_number,
        language=str(merged_airline.get("language") or "en-US"),
        office_hours=office_hours,
        ivr=ivr,
        voice_id=voice_id,
        agent_name=agent_name,
        temperature=temperature,
        max_duration_minutes=max_duration,
        cabin=str(trip_raw.get("cabin") or "Economy"),
        party_summary=str(trip_raw.get("party_summary") or "1 adult"),
        outbound=outbound,
        return_leg=return_leg,
        web_benchmark=str(trip_raw.get("web_benchmark") or ""),
        already_known=already_known,
        canned_answers=canned,
        questions=questions,
        keywords=keywords,
        account_id=account_id,
        prior_call_reference=str(trip_raw.get("prior_call_reference") or ""),
        decision_spec=raw.get("decision_spec"),
        record=record,
        sample_brief=sample_brief,
    )
