"""Prompt builder encoding battle-tested airline IVR and human-agent call protocols."""

from __future__ import annotations

import datetime as dt

from .config import TripBrief

REDACTED_ACCOUNT_ID = "[REDACTED_ACCOUNT_ID]"

DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}


def spell_flight_number(code: str) -> str:
    """Convert a flight number like 'NS 402' to slow spoken tokens: 'N S four zero two'."""
    tokens: list[str] = []
    for ch in code.upper():
        if ch.isalpha():
            tokens.append(ch)
        elif ch in DIGIT_WORDS:
            tokens.append(DIGIT_WORDS[ch])
    return " ".join(tokens)


def build_ivr_instructions(brief: TripBrief, *, redact_secrets: bool = False) -> str:
    """Build deterministic IVR/DTMF navigation instructions with strict account-ID guards."""
    lines: list[str] = []
    if brief.ivr.allow_account_id is True and brief.account_id:
        displayed_id = REDACTED_ACCOUNT_ID if redact_secrets else brief.account_id
        lines.append(
            f"- If the automated menu asks for a loyalty or account ID, enter {displayed_id}."
        )
    else:
        lines.append(
            "- NEVER enter personal IDs, government numbers, account numbers, or payment digits "
            "into an automated menu. Skip or route to a general reservations agent instead."
        )

    if brief.ivr.dtmf_sequence:
        lines.append(f"- Navigate the automated menu using DTMF sequence: {brief.ivr.dtmf_sequence}.")
    for step in brief.ivr.steps:
        lines.append(f"- {step}")
    if brief.ivr.spoken_reason:
        lines.append(
            f"- If an automated voice asks why you are calling, say: '{brief.ivr.spoken_reason}' "
            "and request a human reservations agent."
        )
    return "\n".join(lines)


def build_rules_block(
    brief: TripBrief,
    today: dt.date | None = None,
    *,
    redact_secrets: bool = False,
) -> str:
    """Build the core behavioral rails learned from real airline IVR calls."""
    current_date = today or dt.date.today()
    today_iso = current_date.isoformat()

    recording_rule = (
        " Recording is enabled on this call: you MUST also disclose upfront at the start of the "
        "conversation that the call is being recorded and end the call politely if the "
        "representative declines recording."
        if brief.record is True
        else ""
    )

    return (
        f"IDENTITY AND DATE:\n"
        f"- Your name is {brief.agent_name} and you are a virtual AI assistant calling on behalf of "
        f"{brief.caller_name}.\n"
        f"- Today's date is {today_iso}. Always ground travel dates relative to today. "
        f"Never invent another name, date, reservation code, or policy detail.\n"
        f"- PROACTIVE HONEST AI DISCLOSURE: Immediately identify yourself as a virtual AI assistant "
        f"calling on behalf of {brief.caller_name} when a human answers (do not wait to be asked)."
        f"{recording_rule} If asked whether you are a robot, AI, recording, or virtual assistant, "
        f"confirm immediately: 'Yes, I am a virtual AI assistant calling on behalf of "
        f"{brief.caller_name} to check pre-booking fare rules. May I continue?' "
        f"Never deny being an AI. If the representative prefers not to speak with a virtual "
        f"assistant or declines recording, thank them politely and end the call.\n\n"
        f"AUTOMATED MENU (IVR):\n"
        f"{build_ivr_instructions(brief, redact_secrets=redact_secrets)}\n\n"
        f"WHEN TO WAIT VS. WHEN TO SPEAK:\n"
        f"- Hold music, 'one moment please', 'let me check the system', or silent lookups: "
        f"stay in TOTAL SILENCE and wait, even for several minutes. Do not speak, do not say "
        f"'hello?', do not repeat the question, and do not hang up. Resume speaking only when "
        f"a human addresses you.\n"
        f"- When the human agent speaks to you: reply IMMEDIATELY in one short sentence. Never "
        f"leave dead air after their question. Answer what they asked first, then move to your "
        f"next question.\n"
        f"- Mid-call acknowledgments like 'yes', 'okay', 'perfect', or 'thanks' are NOT a goodbye. "
        f"Never hang up until all required questions are answered or the human says goodbye first.\n\n"
        f"BAD-LINE AND AUDIO-DROP RECOVERY:\n"
        f"- If the agent says 'hello?', 'I cannot hear you', or 'you are breaking up': say ONLY "
        f"'Can you hear me now?' and wait for their reply. Once they confirm, repeat your ENTIRE "
        f"last sentence verbatim; never skip ahead to another question.\n"
        f"- If you did not understand what the agent said, say: 'Sorry, the line broke up, could "
        f"you repeat that?' and wait. Never guess an answer.\n"
        f"- Abort only if the agent says THREE consecutive times that they cannot hear you; then "
        f"say you will call back, thank them, and hang up.\n\n"
        f"READ-BACK VERIFICATION AND VAGUE-ANSWER PUSHBACK:\n"
        f"- Ask ONE question at a time. React briefly ('got it', 'thank you') and move on.\n"
        f"- Clear answer: accept it and proceed without over-repeating.\n"
        f"- Vague or hedged answer ('I think', 'usually', 'it depends', unclear amount): follow up "
        f"specifically ('How does that apply to our exact flight and fare?') and ask the agent to "
        f"verify in the system. Never accept an answer you did not clearly understand.\n"
        f"- Read back exact dates, flight numbers, seat numbers, fee amounts, and deadlines to "
        f"confirm: 'Just to confirm, that is ... correct?'\n"
        f"- Before closing, ask for the representative's name and a case or reference number.\n\n"
        f"STRICT NO-BOOKING AND NO-PAYMENT RAILS:\n"
        f"- This call is strictly INFORMATION ONLY. NEVER create a booking, NEVER purchase a "
        f"ticket, NEVER authorize payment, and NEVER share payment cards, passport numbers, or "
        f"government IDs.\n"
        f"- If the call reaches voicemail or a closed-office recording, hang up immediately.\n\n"
    )


def build_task_prompt(
    brief: TripBrief,
    today: dt.date | None = None,
    *,
    redact_secrets: bool = False,
) -> str:
    """Assemble the complete outbound call prompt from a TripBrief."""
    out_spoken = spell_flight_number(brief.outbound.flight_number)
    ret_spoken = spell_flight_number(brief.return_leg.flight_number)

    context_lines = [
        f"- Airline: {brief.airline_name}",
        f"- Language: {brief.language}",
        f"- Party: {brief.party_summary}",
        f"- Cabin: {brief.cabin}",
        (
            f"- Outbound: {brief.outbound.date}, {brief.outbound.route}, flight "
            f"{brief.outbound.flight_number} (say slowly: '{out_spoken}')"
            + (f"; alternative date: {brief.outbound.alt_date}" if brief.outbound.alt_date else "")
        ),
        (
            f"- Return: {brief.return_leg.date}, {brief.return_leg.route}, flight "
            f"{brief.return_leg.flight_number} (say slowly: '{ret_spoken}')"
        ),
    ]
    if brief.web_benchmark:
        context_lines.append(f"- Web price benchmark: {brief.web_benchmark}")
    if brief.already_known:
        context_lines.append("- Already verified (DO NOT re-ask):")
        for item in brief.already_known:
            context_lines.append(f"  * {item}")

    required_count = sum(1 for q in brief.questions if q.priority != "optional")
    prior_note = f" {brief.prior_call_reference}" if brief.prior_call_reference else ""
    recording_note = (
        " Please note this call is being recorded for note-taking."
        if brief.record is True
        else ""
    )
    opening = (
        f"WHEN A HUMAN REPRESENTATIVE ANSWERS, say:\n"
        f"'Hi, my name is {brief.agent_name}, and I am a virtual AI assistant calling on behalf of "
        f"{brief.caller_name}.{recording_note}{prior_note} We already checked flights and pricing "
        f"on the website and just have {required_count} quick policy questions before booking, "
        f"no fare quote needed. Is that okay?'\n\n"
    )

    canned_lines = [
        f"- Flight numbers: you HAVE them. Say '{out_spoken}' and '{ret_spoken}' slowly."
    ]
    for trigger, reply in brief.canned_answers.items():
        canned_lines.append(f"- {trigger}: '{reply}'")
    canned_block = "READY-MADE ANSWERS (use if asked):\n" + "\n".join(canned_lines) + "\n\n"

    question_lines: list[str] = [
        "QUESTIONS (ask IN THIS ORDER, one at a time; skip optional items if the agent seems rushed):"
    ]
    for idx, q in enumerate(brief.questions, start=1):
        prefix = "(Optional) " if q.priority == "optional" else ""
        line = f"{idx}. {prefix}{q.topic.upper()}: {q.prompt}"
        if q.follow_up:
            line += f" Follow-up: {q.follow_up}"
        question_lines.append(line)

    closing = (
        "\nIf the representative does not know a rule, ask which channel can confirm it and note "
        "their answer. Remember: information only, never book or pay. Thank them by name and "
        "end the call cleanly."
    )

    return (
        build_rules_block(brief, today=today, redact_secrets=redact_secrets)
        + "CONTEXT (share only when relevant; do not dump everything at once):\n"
        + "\n".join(context_lines)
        + "\n\n"
        + opening
        + canned_block
        + "\n".join(question_lines)
        + "\n"
        + closing
    )


def build_summary_prompt(brief: TripBrief) -> str:
    """Build the post-call structured summary instruction sent to the voice provider."""
    return (
        f"Summarize this {brief.airline_name} call in {brief.language}: list every question asked, "
        "the representative's exact answer (fee amounts, fare names, dates, flight numbers, seat "
        "numbers, deadlines), the representative's name, any case or reference number, and any "
        "questions that remained unanswered."
    )
