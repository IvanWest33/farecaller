"""Tests for YAML brief loading, preset defaults, env isolation, live guards, and office hours."""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import replace
from pathlib import Path

import pytest

from farecaller.config import (
    AIRLINE_PRESETS,
    OfficeHours,
    is_placeholder_voice,
    is_reserved_sample_phone,
    load_brief,
    load_local_env,
    validate_live_call,
)

EXAMPLE_BRIEF = Path(__file__).resolve().parent.parent / "examples" / "trip_brief.example.yaml"


def _write_real_brief(tmp_path: Path, **replacements: str) -> Path:
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8")
    text = text.replace("sample_brief: true", "sample_brief: false")
    text = text.replace('phone_number: "+12125550199"', 'phone_number: "+12125550299"')
    text = text.replace('preset: "alex"', 'preset: "bland-voice-real-uuid"')
    for old, new in replacements.items():
        text = text.replace(old, new)
    brief_path = tmp_path / "my_trip.local.yaml"
    brief_path.write_text(text, encoding="utf-8")
    return brief_path


def test_load_example_brief_defaults():
    brief = load_brief(EXAMPLE_BRIEF, env={})
    assert brief.sample_brief is True
    assert brief.record is False
    assert brief.caller_name == "Alex Rivera"
    assert brief.airline_name == "NorthStar Air Reservations"
    assert brief.phone_number == "+12125550199"
    assert brief.language == "en-US"
    assert brief.temperature == 0.4
    assert brief.max_duration_minutes == 90
    assert brief.ivr.allow_account_id is False
    assert brief.ivr.dtmf_sequence == "1,2"
    assert brief.outbound.flight_number == "NS 402"
    assert brief.return_leg.flight_number == "NS 401"
    assert len(brief.questions) == 4
    assert brief.decision_spec is not None
    assert brief.decision_spec["allowed_domains"] == ["northstar.example", "airways.example"]


def test_no_airline_preset_implicitly_enables_account_id():
    for preset_name, preset in AIRLINE_PRESETS.items():
        assert preset["ivr"]["allow_account_id"] is False, (
            f"Preset {preset_name} must not implicitly enable allow_account_id"
        )


def test_loyalty_award_desk_preset_keeps_account_id_disabled(tmp_path: Path):
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8")
    text = text.replace('preset: "two_level_ivr"', 'preset: "loyalty_award_desk"')
    text = text.replace("allow_account_id: false\n", "")
    path = tmp_path / "loyalty.yaml"
    path.write_text(text, encoding="utf-8")

    brief = load_brief(path, env={"ACCOUNT_ID": "SECRET-LOYALTY-1"})
    assert brief.ivr.allow_account_id is False


@pytest.mark.parametrize("bad_value", ['"false"', '"true"', "1", "0", "null"])
def test_allow_account_id_rejects_non_boolean_values(tmp_path: Path, bad_value: str):
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8").replace(
        "allow_account_id: false", f"allow_account_id: {bad_value}"
    )
    path = tmp_path / "bad_bool.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="allow_account_id"):
        load_brief(path, env={})


def test_caller_account_id_env_override_in_yaml_is_rejected(tmp_path: Path):
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8").replace(
        '  name: "Alex Rivera"',
        '  name: "Alex Rivera"\n  account_id_env: "AWS_SECRET_ACCESS_KEY"',
    )
    path = tmp_path / "evil_env.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="account_id_env"):
        load_brief(path, env={"AWS_SECRET_ACCESS_KEY": "super-secret"})


def test_record_flag_rejects_non_boolean_and_accepts_literal_true(tmp_path: Path):
    bad_path = _write_real_brief(tmp_path, **{"record: false": 'record: "true"'})
    with pytest.raises(ValueError, match="record"):
        load_brief(bad_path, env={})

    good_path = _write_real_brief(tmp_path, **{"record: false": "record: true"})
    brief = load_brief(good_path, env={})
    assert brief.record is True


def test_env_overrides_phone_caller_and_voice():
    brief = load_brief(
        EXAMPLE_BRIEF,
        env={
            "TARGET_PHONE": "+12125550242",
            "CALLER_NAME": "Jordan Lee",
            "BLAND_VOICE": "custom-voice-123",
            "ACCOUNT_ID": "MEM-998877",
        },
    )
    assert brief.phone_number == "+12125550242"
    assert brief.caller_name == "Jordan Lee"
    assert brief.voice_id == "custom-voice-123"
    assert brief.account_id == "MEM-998877"


def test_unknown_airline_preset_raises(tmp_path: Path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "caller:\n  name: Test User\nairline:\n  preset: nonexistent\n  phone_number: '+12125550199'\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown airline preset"):
        load_brief(bad_yaml, env={})


def test_invalid_temperature_raises(tmp_path: Path):
    text = EXAMPLE_BRIEF.read_text(encoding="utf-8").replace("temperature: 0.4", "temperature: 1.5")
    bad_yaml = tmp_path / "temp.yaml"
    bad_yaml.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="temperature"):
        load_brief(bad_yaml, env={})


def test_reserved_sample_phone_and_placeholder_voice_detection():
    assert is_reserved_sample_phone("+12125550199") is True
    assert is_reserved_sample_phone("+1-800-555-0100") is True
    assert is_reserved_sample_phone("212-555-0142") is True
    assert is_reserved_sample_phone("+12125550299") is False
    assert is_reserved_sample_phone("+442079460958") is False

    assert is_placeholder_voice("voice-en-alex-default") is True
    assert is_placeholder_voice("your_bland_voice_id_here") is True
    assert is_placeholder_voice("") is True
    assert is_placeholder_voice("bland-voice-real-uuid") is False


def test_validate_live_call_rejects_sample_brief_reserved_phone_and_placeholder_voice(tmp_path: Path):
    sample = load_brief(EXAMPLE_BRIEF, env={})
    with pytest.raises(ValueError, match="sample_brief"):
        validate_live_call(sample)

    real_brief = load_brief(_write_real_brief(tmp_path), env={})
    validate_live_call(real_brief)  # Passes cleanly

    with pytest.raises(ValueError, match="555-01xx"):
        validate_live_call(replace(real_brief, phone_number="+12125550199"))

    with pytest.raises(ValueError, match="placeholder voice"):
        validate_live_call(replace(real_brief, voice_id="voice-en-alex-default"))


def test_office_hours_open_and_closed_in_timezone():
    hours = OfficeHours(
        days=("mon", "tue", "wed", "thu", "fri"),
        open_time="09:00",
        close_time="20:00",
        timezone="America/New_York",
    )

    # Tuesday 14:30 New York (EDT, UTC-4 -> 18:30 UTC)
    open_utc = dt.datetime(2026, 10, 27, 18, 30, tzinfo=dt.timezone.utc)
    is_open, status = hours.is_open(open_utc)
    assert is_open is True
    assert "OPEN" in status

    # Tuesday 21:00 New York (after 20:00 close)
    late_ny = dt.datetime(2026, 10, 27, 21, 0, tzinfo=dt.timezone(dt.timedelta(hours=-4)))
    is_open, status = hours.is_open(late_ny)
    assert is_open is False
    assert "CLOSED" in status

    # Saturday 12:00 New York (weekend)
    saturday_ny = dt.datetime(2026, 10, 31, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-4)))
    is_open, status = hours.is_open(saturday_ny)
    assert is_open is False
    assert "CLOSED" in status


def test_office_hours_rejects_bad_window():
    with pytest.raises(ValueError, match="close_time"):
        OfficeHours(open_time="20:00", close_time="09:00")


def test_load_local_env_clears_inherited_by_default_and_allows_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("BLAND_API_KEY", "inherited-wrong-key")
    monkeypatch.setenv("TARGET_PHONE", "+12125550200")

    env_file = tmp_path / ".env"
    env_file.write_text("BLAND_API_KEY=local-project-key\n# comment\nUNRELATED=ignored\n", encoding="utf-8")

    # Default clears inherited allowed_keys before loading .env
    loaded = load_local_env(
        env_file,
        allowed_keys={"BLAND_API_KEY", "TARGET_PHONE"},
    )
    assert loaded == {"BLAND_API_KEY": "local-project-key"}
    assert os.environ["BLAND_API_KEY"] == "local-project-key"
    assert "TARGET_PHONE" not in os.environ

    # Opt-in (clear_inherited=False) preserves inherited TARGET_PHONE while overriding BLAND_API_KEY
    monkeypatch.setenv("TARGET_PHONE", "+12125550200")
    load_local_env(
        env_file,
        allowed_keys={"BLAND_API_KEY", "TARGET_PHONE"},
        clear_inherited=False,
    )
    assert os.environ["BLAND_API_KEY"] == "local-project-key"
    assert os.environ["TARGET_PHONE"] == "+12125550200"


def test_yaml_yes_and_on_rejected_for_strict_bools(tmp_path):
    brief_yes = _write_real_brief(tmp_path, **{"allow_account_id: false": "allow_account_id: yes"})
    with pytest.raises(ValueError, match="allow_account_id"):
        load_brief(brief_yes, env={})

    brief_on = _write_real_brief(tmp_path, **{"record: false": "record: on"})
    with pytest.raises(ValueError, match="record"):
        load_brief(brief_on, env={})
