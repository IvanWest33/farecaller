"""Tests for the deterministic fail-closed pre-purchase candidate gate and points-vs-cash engine."""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import pytest

from farecaller.config import load_brief
from farecaller.fare_decision import (
    BuyTargetStep,
    PointsEvaluation,
    PointsOption,
    TripSpec,
    build_assessment_request,
    compare_cash_vs_points,
    eligible,
    evaluate_points_option,
    format_alert,
    new_leads,
    should_send_alert,
)

EXAMPLE_BRIEF = Path(__file__).resolve().parent.parent / "examples" / "trip_brief.example.yaml"


def make_spec() -> TripSpec:
    return TripSpec(
        outbound_origin="JFK",
        outbound_destinations=("MAD", "BCN"),
        return_origin="MAD",
        return_destination="JFK",
        arrival_window_start=dt.date(2027, 5, 18),
        arrival_window_end=dt.date(2027, 5, 22),
        return_window_start=dt.date(2027, 6, 11),
        return_window_end=dt.date(2027, 6, 16),
        currency="USD",
        adults=2,
        children=0,
        infants=1,
        buy_targets=(
            BuyTargetStep(before=dt.date(2026, 12, 1), max_adult_fare=1200.0),
            BuyTargetStep(before=None, max_adult_fare=1450.0),
        ),
        allowed_domains=("northstar.example", "airways.example"),
        require_cabin_confirmed=True,
        require_lie_flat=True,
        require_party_rules_confirmed=True,
        max_stops=2,
    )


def make_valid_result() -> tuple[dict, set[str]]:
    booking_url = "https://booking.northstar.example/offer/verified-001"
    quote = {
        "outbound_origin": "JFK",
        "outbound_destination": "MAD",
        "arrival_date": "2027-05-19",
        "return_origin": "MAD",
        "return_destination": "JFK",
        "return_date": "2027-06-13",
        "currency": "USD",
        "adults": 2,
        "children": 0,
        "infants": 1,
        "adult_fare": 1150,
        "infant_or_child_total": 150,
        "positioning_total": 0,
        "comfort_extras": 0,
        "party_total": 2450,
        "live_airline_quote": True,
        "cabin_confirmed": True,
        "lie_flat_confirmed": True,
        "party_rules_confirmed": True,
        "both_longhaul_overnight": True,
        "comfort_acceptable": True,
        "comfort_summary": "Direct transatlantic flights, bulkhead bassinet row confirmed, sensible evening departure.",
        "outbound_stops": 0,
        "return_stops": 0,
        "outbound_duration_minutes": 445,
        "return_duration_minutes": 500,
        "all_mandatory_costs_quoted": True,
        "booking_url": booking_url,
        "itinerary": "NS402 JFK-MAD 2027-05-19; NS401 MAD-JFK 2027-06-13.",
    }
    result = {
        "decision": "BUY_NOW",
        "reason": "Candidate live airline fare below target bar with infant rules confirmed.",
        "quote": quote,
    }
    return result, {booking_url}


def test_complete_quote_passes():
    spec = make_spec()
    result, sources = make_valid_result()
    assert eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))


def test_stepped_buy_target_date_cutoff():
    spec = make_spec()
    result, sources = make_valid_result()
    result["quote"]["adult_fare"] = 1350
    result["quote"]["party_total"] = 2850

    # Rejected before 2026-12-01 (bar is 1200)
    assert not eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 11, 15))
    # Accepted on/after 2026-12-01 (bar rises to 1450)
    assert eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 12, 1))


@pytest.mark.parametrize("bad_confirmed", [False, "true", "yes", 1, None])
def test_party_confirmed_requires_literal_true(bad_confirmed):
    spec = make_spec()
    result, sources = make_valid_result()
    assert not eligible(
        result, sources, spec, party_confirmed=bad_confirmed, today=dt.date(2026, 10, 1)
    )


def test_missing_or_invalid_comfort_and_boolean_fields_fail_closed():
    spec = make_spec()
    base_result, sources = make_valid_result()
    cases = {
        "outbound_stops": [-1, True, "0", 3, 1.0],
        "return_stops": [-1, True, "1", 3, 0.0],
        "outbound_duration_minutes": [0, -10, True, float("nan"), 445.0],
        "return_duration_minutes": [0, -10, True, float("inf"), 500.0],
        "lie_flat_confirmed": [False, "true", 1],
        "both_longhaul_overnight": ["true", 1],
        "comfort_acceptable": [False, "true", 1],
        "comfort_summary": ["", "   ", None, True],
        "party_rules_confirmed": [False, "true", 1],
        "live_airline_quote": [False, "true", 1],
        "cabin_confirmed": [False, "true", 1],
        "all_mandatory_costs_quoted": [False, "true", 1],
    }
    for field_name, bad_values in cases.items():
        for bad in bad_values:
            candidate = copy.deepcopy(base_result)
            candidate["quote"][field_name] = bad
            assert not eligible(
                candidate, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1)
            ), f"Expected failure for {field_name}={bad!r}"

        missing = copy.deepcopy(base_result)
        del missing["quote"][field_name]
        assert not eligible(
            missing, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1)
        ), f"Expected failure when {field_name} is missing"


def test_passenger_counts_require_exact_integers():
    spec = make_spec()
    base_result, sources = make_valid_result()

    # Floats and booleans must never pass Python equality checks like 2.0 == 2 or True == 1
    for field_name, bad_val in (
        ("adults", 2.0),
        ("adults", True),
        ("children", False),
        ("children", 0.0),
        ("infants", True),
        ("infants", 1.0),
    ):
        candidate = copy.deepcopy(base_result)
        candidate["quote"][field_name] = bad_val
        assert not eligible(
            candidate, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1)
        )

    # TripSpec constructor rejects float/bool/non-positive counts
    with pytest.raises(ValueError, match="adults"):
        TripSpec(
            outbound_origin="JFK",
            outbound_destinations=("MAD",),
            return_origin="MAD",
            return_destination="JFK",
            arrival_window_start=dt.date(2027, 5, 18),
            arrival_window_end=dt.date(2027, 5, 22),
            return_window_start=dt.date(2027, 6, 11),
            return_window_end=dt.date(2027, 6, 16),
            currency="USD",
            adults=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="adults"):
        TripSpec(
            outbound_origin="JFK",
            outbound_destinations=("MAD",),
            return_origin="MAD",
            return_destination="JFK",
            arrival_window_start=dt.date(2027, 5, 18),
            arrival_window_end=dt.date(2027, 5, 22),
            return_window_start=dt.date(2027, 6, 11),
            return_window_end=dt.date(2027, 6, 16),
            currency="USD",
            adults=2.0,  # type: ignore[arg-type]
        )


def test_strict_from_dict_and_threshold_overflow_safety():
    brief = load_brief(EXAMPLE_BRIEF, env={})
    base_dict = copy.deepcopy(brief.decision_spec)
    assert base_dict is not None

    bad_bool = copy.deepcopy(base_dict)
    bad_bool["require_cabin_confirmed"] = "false"
    with pytest.raises(ValueError, match="literal bool"):
        TripSpec.from_dict(bad_bool)

    bad_adults = copy.deepcopy(base_dict)
    bad_adults["adults"] = 2.0
    with pytest.raises(ValueError, match="adults"):
        TripSpec.from_dict(bad_adults)

    for bad_bar in (float("nan"), float("inf"), -100, 0, True, "1200", 10**400, 1e308):
        with pytest.raises(ValueError):
            BuyTargetStep(before=None, max_adult_fare=bad_bar)  # type: ignore[arg-type]

    # Oversized integers / floats in quote fail cleanly without OverflowError
    spec = make_spec()
    result, sources = make_valid_result()
    for huge in (10**400, 1e308, float("inf"), float("-inf"), float("nan")):
        candidate = copy.deepcopy(result)
        candidate["quote"]["adult_fare"] = huge
        candidate["quote"]["party_total"] = huge
        assert not eligible(
            candidate, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1)
        )


def test_daytime_multi_stop_trip_allowed_when_within_max_stops():
    spec = make_spec()
    result, sources = make_valid_result()
    result["quote"].update(
        outbound_duration_minutes=980,
        both_longhaul_overnight=False,
        outbound_stops=2,
    )
    assert eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))


def test_wrong_route_and_dates_rejected():
    spec = make_spec()
    result, sources = make_valid_result()

    wrong_ret = copy.deepcopy(result)
    wrong_ret["quote"]["return_destination"] = "EWR"
    assert not eligible(wrong_ret, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))

    late_arrival = copy.deepcopy(result)
    late_arrival["quote"]["arrival_date"] = "2027-05-29"
    assert not eligible(late_arrival, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))

    wrong_return = copy.deepcopy(result)
    wrong_return["quote"]["return_date"] = "2027-07-01"
    assert not eligible(wrong_return, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))


def test_arithmetic_sum_and_comfort_extras_enforced():
    spec = make_spec()
    result, sources = make_valid_result()

    # Mismatched total rejected
    bad_sum = copy.deepcopy(result)
    bad_sum["quote"]["party_total"] = 2200
    assert not eligible(bad_sum, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))

    # Adding lounge/hotel comfort extras requires updating party_total
    result["quote"]["comfort_extras"] = 250
    assert not eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))
    result["quote"]["party_total"] += 250
    assert eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))

    # NaN rejected
    result["quote"]["adult_fare"] = float("nan")
    assert not eligible(result, sources, spec, party_confirmed=True, today=dt.date(2026, 10, 1))


def test_unretrieved_source_and_untrusted_domain_rejected():
    spec = make_spec()
    result, _ = make_valid_result()
    assert not eligible(result, set(), spec, party_confirmed=True, today=dt.date(2026, 10, 1))

    spoofed = copy.deepcopy(result)
    bad_url = "https://evil-northstar.example.attacker.com/deal"
    spoofed["quote"]["booking_url"] = bad_url
    assert not eligible(spoofed, {bad_url}, spec, party_confirmed=True, today=dt.date(2026, 10, 1))


def test_points_economics_ignores_unverified_bonus_and_respects_cap():
    unverified = evaluate_points_option(
        PointsOption(
            points_per_adult=100_000,
            adults=2,
            cost_per_1k_points=12.0,
            taxes_per_adult=220.0,
            infant_or_child_cash_total=150.0,
            transfer_bonus_pct=30.0,
            transfer_bonus_verified=False,
            live_award_inventory=True,
        )
    )
    assert unverified.bonus_applied is False
    assert unverified.base_points_needed == 200_000
    assert unverified.points_acquisition_cost == 2400.0
    assert unverified.adult_effective_fare == 1420.0
    assert unverified.party_total == 2990.0

    verified_capped = evaluate_points_option(
        PointsOption(
            points_per_adult=100_000,
            adults=2,
            cost_per_1k_points=12.0,
            taxes_per_adult=220.0,
            infant_or_child_cash_total=150.0,
            transfer_bonus_pct=30.0,
            transfer_bonus_verified=True,
            transfer_bonus_cap_points=20_000,
            live_award_inventory=True,
        )
    )
    assert verified_capped.bonus_applied is True
    assert verified_capped.bonus_points_applied == 20_000
    assert verified_capped.base_points_needed == 180_000
    assert verified_capped.points_acquisition_cost == 2160.0
    assert verified_capped.adult_effective_fare == 1300.0
    assert verified_capped.party_total == 2750.0


def test_points_and_comparison_reject_malformed_bools_ints_and_overflows():
    with pytest.raises(ValueError, match="adults"):
        evaluate_points_option(
            PointsOption(
                points_per_adult=80_000,
                adults=2.0,  # type: ignore[arg-type]
                cost_per_1k_points=10.0,
                taxes_per_adult=150.0,
            )
        )

    with pytest.raises(ValueError, match="literal bool"):
        evaluate_points_option(
            PointsOption(
                points_per_adult=80_000,
                adults=2,
                cost_per_1k_points=10.0,
                taxes_per_adult=150.0,
                live_award_inventory="true",  # type: ignore[arg-type]
            )
        )

    with pytest.raises(ValueError):
        evaluate_points_option(
            PointsOption(
                points_per_adult=10**400,
                adults=2,
                cost_per_1k_points=10.0,
                taxes_per_adult=150.0,
            )
        )

    good_eval = evaluate_points_option(
        PointsOption(
            points_per_adult=80_000,
            adults=2,
            cost_per_1k_points=10.0,
            taxes_per_adult=150.0,
            live_award_inventory=True,
        )
    )
    for bad_cash in (float("nan"), float("inf"), -50.0, 0.0, 10**400, True):
        with pytest.raises(ValueError):
            compare_cash_vs_points(
                cash_adult_fare=bad_cash,  # type: ignore[arg-type]
                cash_party_total=2450.0,
                points_eval=good_eval,
                target_adult_bar=1200.0,
            )

    bad_points_eval = PointsEvaluation(
        total_award_points=160_000,
        base_points_needed=160_000,
        bonus_points_applied=0,
        points_acquisition_cost=1600.0,
        adult_effective_fare=950.0,
        party_total=1900.0,
        effective_cost_per_1k_award_points=10.0,
        live_award_inventory="true",  # type: ignore[arg-type]
        bonus_applied=False,
    )
    with pytest.raises(ValueError, match="literal bool"):
        compare_cash_vs_points(
            cash_adult_fare=1150.0,
            cash_party_total=2450.0,
            points_eval=bad_points_eval,
            target_adult_bar=1200.0,
        )


def test_compare_cash_vs_points_requires_live_inventory():
    unverified_points = evaluate_points_option(
        PointsOption(
            points_per_adult=80_000,
            adults=2,
            cost_per_1k_points=10.0,
            taxes_per_adult=150.0,
            live_award_inventory=False,
        )
    )
    res = compare_cash_vs_points(
        cash_adult_fare=1150.0,
        cash_party_total=2450.0,
        points_eval=unverified_points,
        target_adult_bar=1200.0,
    )
    assert res["stage"] == "candidate_pre_purchase_gate"
    assert res["winner"] == "cash"
    assert res["clears_target"] is True

    verified_points = evaluate_points_option(
        PointsOption(
            points_per_adult=80_000,
            adults=2,
            cost_per_1k_points=10.0,
            taxes_per_adult=150.0,
            live_award_inventory=True,
        )
    )
    res2 = compare_cash_vs_points(
        cash_adult_fare=1150.0,
        cash_party_total=2450.0,
        points_eval=verified_points,
        target_adult_bar=1200.0,
    )
    assert res2["stage"] == "candidate_pre_purchase_gate"
    assert res2["winner"] == "points"
    assert res2["clears_target"] is True
    assert res2["savings"] == 550.0


def test_leads_dedup_alert_dedup_and_request_builder():
    news = [{"headline": "a", "url": "u1"}, {"headline": "b", "url": "u2"}]
    assert new_leads(news, {"u1", "u2"}) == []
    assert new_leads(news, {"u1"}) == [news[1]]

    spec = make_spec()
    req = build_assessment_request(news, spec, today=dt.date(2026, 10, 27))
    assert req["reasoning"] == {"effort": "medium"}
    assert req["tools"] == [{"type": "web_search"}]

    result, _ = make_valid_result()
    send, sig = should_send_alert(result["quote"], {})
    assert send is True
    # Small 1% drop does not re-alert
    result["quote"]["party_total"] = 2425
    send_again, _ = should_send_alert(result["quote"], {sig: 2450})
    assert send_again is False
    # 5% drop does re-alert
    result["quote"]["party_total"] = 2300
    send_drop, _ = should_send_alert(result["quote"], {sig: 2450})
    assert send_drop is True

    msg = format_alert(result)
    assert msg.startswith("BUY NOW CANDIDATE (pre-purchase gate): JFK -> MAD / MAD -> JFK\n")
    assert "Verify live checkout before booking:" in msg
    assert "2 adult(s) + 1 lap infant(s)" in msg


def test_spec_loads_from_example_brief_yaml():
    brief = load_brief(EXAMPLE_BRIEF, env={})
    assert brief.decision_spec is not None
    spec = TripSpec.from_dict(brief.decision_spec)
    assert spec.outbound_origin == "JFK"
    assert spec.outbound_destinations == ("MAD",)
    assert spec.allowed_domains == ("northstar.example", "airways.example")
    assert spec.target_bar(dt.date(2026, 10, 1)) == 1200.0
    assert spec.target_bar(dt.date(2027, 1, 1)) == 1450.0
