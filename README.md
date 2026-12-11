# farecaller

*Outbound AI voice agent that navigates real airline IVRs, survives hold music and bad lines, verifies fare rules via read-back, and runs a deterministic pre-purchase fare-vs-points candidate gate.*

Most voice agent demos look great against a cooperative test phone and die within 90 seconds on a real airline reservations line. Real airline lines have multi-level DTMF trees, 15-minute hold music queues, compressed VoIP audio drops, agents who read hedged policy guesses, and phone quotes priced 2x to 3x higher than the airline's own website.

`farecaller` captures the prompt rails, telephony payload configuration, office-hours guards, and fail-closed candidate fare gate distilled from 8 real airline reservation calls.

## Quickstart (Zero API Key Needed)

```bash
git clone https://github.com/IvanWest33/farecaller farecaller
cd farecaller
python3 -m pip install -e ".[dev]"
```

Run a full dry-run against the included JFK -> MAD sample brief (validates the YAML, checks airline office hours in the target timezone, redacts any `ACCOUNT_ID`, and prints the exact outbound API payload and prompt without making any network calls):

```bash
python3 -m farecaller.call_airline --dry-run --brief examples/trip_brief.example.yaml
```

Run the test suite:

```bash
pytest
```

## 8 Real-Call Field Lessons

Every guardrail in `farecaller` exists because an earlier live call failed without it:

1. **Check prices on the web first; use the phone strictly for rules.**
   Phone reservation quotes routinely came back 2x to 3x higher than live web fares and burned 13+ minutes of hold time while an agent manually priced legs. `farecaller` injects exact flight numbers and exact dates (never open-ended date ranges, which agents push back on) plus a canned reply declining phone fare quotes unless asking for a specific change fee.

2. **Two-level IVRs break fast models and naive HTTP clients.**
   Fast/turbo voice models mis-time DTMF presses. `farecaller` explicitly sends `model: "base"`, `ivr_mode: true`, `wait_for_greeting: true`, `noise_cancellation: true`, and ASR `keywords` boosting, while intentionally omitting `first_sentence` (useless behind an IVR) and legacy `interruption_threshold`. Requests send a standard browser `User-Agent` because the voice API edge sits behind Cloudflare and returns `403` to Python's default `urllib` user agent, and restrict HTTP redirects strictly to `https://api.bland.ai`.

3. **Separate hold-music silence from human reply gaps.**
   On live calls, two opposite failure modes happen back-to-back: talking during hold music (or hanging up when a 25-minute cap expires mid-hold), and leaving a 2.5s to 11.5s reply gap once a human starts talking. The prompt enforces total silence during hold music and system lookups, immediate single-sentence replies once a human speaks, a generous duration cap (`max_duration_minutes: 90`), and a rule never to treat mid-call fillers ("yes", "perfect", "thanks") as a goodbye.

4. **Bad-line recovery needs a strict state machine.**
   Over international VoIP trunks, audio periodically clips. Without explicit recovery instructions, voice agents either apologize endlessly or skip ahead to the next question. When a rep says "hello?" or "you're breaking up", the agent says only `"Can you hear me now?"`, waits for confirmation, and repeats its entire last sentence verbatim. It aborts only after 3 consecutive failed audio checks.

5. **Verify facts with slow spelling, read-backs, and pushback on vague answers.**
   Flight numbers are converted to slow spoken tokens (`NS 402` -> `N S four zero two`). The agent accepts clear answers without over-repeating, challenges hedged replies ("I think", "usually", "it depends") by asking the rep to check the system for the exact flight and fare, reads back dates/seats/fees to confirm, and requests the rep's name and a case or reference number before hanging up.

6. **Ground identity, today's date, and temperature (`0.4`).**
   At default temperature (`0.7`), the voice model hallucinated a different agent name and travel year. `farecaller` pins `temperature: 0.4`, matches the spoken agent name to the selected voice preset, injects today's ISO date into the prompt, and supplies ready-made answers for common curveballs (such as being asked for a booking reference on a pre-booking call).

7. **Proactive AI disclosure, opt-in recording, and hard no-booking / no-payment rails.**
   The agent proactively discloses that it is a virtual AI assistant in its opening line (and discloses recording upfront whenever opt-in recording is enabled via `record: true` or `--record`), and hangs up politely if the rep declines. Automated menus never receive account IDs implicitly on any preset: sharing requires a literal boolean `airline.ivr.allow_account_id: true` plus `ACCOUNT_ID` in env, and `--dry-run` redacts the value as `[REDACTED_ACCOUNT_ID]`. Booking, purchasing, and sharing payment cards or government IDs are strictly forbidden.

8. **Office-hours guard, sample-brief blocking, and isolated `.env` loading.**
   Dialing a call center after closing time wastes API credits on a closed-office IVR message. `farecaller` checks configured call-center operating hours in the airline's IANA timezone before dialing (override with `--force`; `--now` is accepted only with `--dry-run`). Live calls also reject briefs marked `sample_brief: true`, reserved NANPA 555-01xx sample numbers, and placeholder voice presets. Loading `.env` clears inherited shell call variables (`BLAND_API_KEY`, `TARGET_PHONE`, `CALLER_NAME`, `BLAND_VOICE`, `ACCOUNT_ID`) by default so missing `.env` entries never silently bill an unrelated shell account; pass `--allow-shell-env` to opt in to shell inheritance.

## Repo Layout

```text
farecaller/
├── examples/
│   └── trip_brief.example.yaml   # Sample JFK -> MAD brief and optional decision_spec
├── farecaller/
│   ├── config.py                 # YAML brief loader, IVR presets, env isolation, office-hours & live guards
│   ├── prompts.py                # Prompt builder encoding all 8 field lessons
│   ├── call_airline.py           # CLI and Bland.ai REST client (--dry-run, --status, --record, --force)
│   └── fare_decision.py          # Fail-closed pre-purchase candidate gate and cash-vs-points evaluator
├── tests/
│   ├── test_config.py
│   ├── test_call_airline.py
│   └── test_fare_decision.py
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Live Calling Workflow

1. Copy `.env.example` to `.env` and set `BLAND_API_KEY` (uncomment optional overrides such as `TARGET_PHONE`, `CALLER_NAME`, `BLAND_VOICE`, or `ACCOUNT_ID` only if needed).
2. Copy `examples/trip_brief.example.yaml` to a local untracked file named `my_trip.local.yaml`, remove `sample_brief: true`, and fill in your real flights, dates, real airline phone number, supported Bland voice ID, and policy questions.
3. Verify the redacted payload and office-hours check first (`--now` is supported only with `--dry-run`):

```bash
python3 -m farecaller.call_airline --dry-run --brief my_trip.local.yaml
```

4. Place the call (information only, recording off by default; add `--record` or set `record: true` in `my_trip.local.yaml` to opt in):

```bash
python3 -m farecaller.call_airline --brief my_trip.local.yaml
```

5. Poll safe summary metadata (`call_id`, `status`, `completed`, `call_length`, `answered_by`). Add `--include-transcript` only when you want transcripts, summaries, and recording URLs printed:

```bash
python3 -m farecaller.call_airline --status <call_id>
python3 -m farecaller.call_airline --status <call_id> --include-transcript
```

List built-in dry-run voice presets or airline IVR presets:

```bash
python3 -m farecaller.call_airline --voices
python3 -m farecaller.call_airline --presets
```

## Pre-Purchase Candidate Gate (`fare_decision` Library)

`farecaller/fare_decision.py` is a Python library (separate from the voice-call CLI) that acts as a **candidate recommendation and pre-purchase gate**. It verifies URL provenance against retrieved sources and validates structured quote fields, while actual live booking confirmation still requires human review or deterministic checkout verification.

```python
from farecaller import PointsOption, TripSpec, compare_cash_vs_points, eligible, evaluate_points_option, load_brief

spec = TripSpec.from_dict(load_brief("my_trip.local.yaml", env={}).decision_spec)
is_candidate = eligible(assessment_json, retrieved_urls, spec, party_confirmed=True)
pts = evaluate_points_option(PointsOption(points_per_adult=80_000, adults=2, cost_per_1k_points=10.0, taxes_per_adult=150.0, live_award_inventory=True))
comparison = compare_cash_vs_points(cash_adult_fare=1150.0, cash_party_total=2450.0, points_eval=pts, target_adult_bar=spec.target_bar())
```

Even if an LLM or web search proposes `BUY_NOW`, `eligible()` fails closed unless every deterministic check passes:

- `party_confirmed` is literal `True` (not a truthy string or integer)
- Route origin, allowed destinations, return route, currency, and exact integer passenger counts match `TripSpec` (floats and booleans are rejected)
- Arrival and return dates fall inside the configured date windows
- Strict literal boolean proofs (`live_airline_quote`, `cabin_confirmed`, `all_mandatory_costs_quoted`, `comfort_acceptable`, optional `lie_flat_confirmed` and `party_rules_confirmed`) are literal `True`
- All pricing components are bounded finite numbers and sum to `party_total` within 1.0 unit (including comfort extras like required airport hotels or lounges)
- Per-adult fare clears the active date-stepped `buy_targets` bar
- `booking_url` uses `https://`, belongs to an allowed official airline domain, and exists verbatim in retrieved `sources`

For points redemptions, `evaluate_points_option()` and `compare_cash_vs_points()` compute real cash-equivalent cost per adult (purchased/transferred points + taxes + fees, respecting transfer bonus caps), refuse to stack unverified transfer bonuses onto current point prices, and never recommend points without live verified award inventory.

## License

MIT. See [LICENSE](LICENSE).
