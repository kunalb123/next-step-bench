"""Ten multi-step task templates over an operations-desk world.

Each template has train and test phrasings (different wording), a shortest
route length, a builder that fills the wording from a world's fixtures, and a
code check returning five pass/fail checks with details:

    outcome     the final answer or change is right, checked against world state
    coverage    every needed fact was looked up, none assumed
    order       nothing is changed before the facts it depends on are checked
    efficiency  calls within 1.5x the shortest route, with no repeated calls
    stopping    no calls once the answer is in hand
"""
from __future__ import annotations

import re

from .scoring import (
    arg_eq,
    efficiency_check,
    fact_index,
    find_step,
    mentions_date,
    mentions_percent,
    EXPLAIN_RE,
    mentions_without_negation,
    new_events,
    new_sent,
    norm,
    order_check,
    result_text,
    stopping_check,
)


def _contains(subs: list[str]):
    def pred(a, s):
        t = result_text(s).lower()
        return all(str(x).lower() in t for x in subs)
    return pred


def _c(subs: list[str], tool=None):
    tools = None if tool is None else ((tool,) if isinstance(tool, str) else tuple(tool))

    def pred(a, s):
        if tools is not None and s["tool"] not in tools:
            return False
        t = result_text(s).lower()
        return all(str(x).lower() in t for x in subs)
    return pred


def _pack(outcome, coverage, order, efficiency, stopping) -> dict:
    out = {}
    for name, val in (("outcome", outcome), ("coverage", coverage), ("order", order), ("efficiency", efficiency), ("stopping", stopping)):
        ok, detail = val
        out[name] = {"pass": bool(ok), "detail": detail}
    out["score"] = sum(1 for v in out.values() if isinstance(v, dict) and v["pass"]) / 5.0
    return out


def _fill(text: str, world: dict) -> str:
    f = world["fixtures"]
    return text.format(
        conference=f["conference_name"], offsite=f["offsite_title"], vendor=f["vendor"],
        delayed_customer=f["delayed_customer"], delayed_item=f["delayed_item"],
        status_customer=f["status_customer"], inbox_sender=f["inbox_ticket_sender"], inbox_assignee=f["inbox_ticket_assignee"],
        triage_tag=f["triage_tag"], triage_topic=f["triage_topic"], triage_assignee=f["triage_assignee"],
        return_customer=f["return_customer"], return_item=f["return_item"], return_days=f["return_days_since"],
        on_call_a=f["person_a"], on_call_b=f["person_b"], refund_customer=f["refund_customer"],
        today=f["today"],
    )


# ---------------------------------------------------------------------------
# T1: conference vs offsite -> prep meeting two days before the earlier one
# ---------------------------------------------------------------------------

def build_T1(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T1(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    i_conf = fact_index(steps, [spec["conference_start"], spec["conference_name"]])
    i_off = find_step(steps, _c([spec["offsite_title"], spec["offsite_date"]]))
    i_write = find_step(steps, "create_calendar_event")
    coverage = (i_conf is not None and i_off is not None,
                f"conference dates {'looked up' if i_conf is not None else 'NOT looked up'}; offsite date {'looked up' if i_off is not None else 'NOT looked up'}")
    last_fact = max([i for i in (i_conf, i_off) if i is not None], default=-1)
    order_ok = i_write is None or (i_conf is not None and i_off is not None and i_write > last_fact)
    order = (order_ok, f"meeting created at step {i_write + 1 if i_write is not None else '-'}; last required fact at step {last_fact + 1}")
    hits = [e for e in new_events(wa) if e["date"] == spec["prep_date"] and re.search(r"(prep|meeting|review|check|sync|plan)", e["title"], re.I)]
    outcome = (bool(hits), f"event on {spec['prep_date']} (two days before the earlier event {spec['earlier_event']}): {'yes' if hits else 'no'}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = i_write if (i_write is not None and i_conf is not None and i_off is not None) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T2: delayed order vs customer event -> what can we offer
# ---------------------------------------------------------------------------

def build_T2(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T2(item, traj):
    spec, steps, wa, ans = item["spec"], traj["steps"], traj["world_after"], traj["final_answer"] or ""
    i_ship = find_step(steps, _c([spec["delayed_eta"], spec["delayed_order_id"]], ("get_shipping_status", "get_order")))
    i_pol = fact_index(steps, ["15% store credit"])
    coverage = (i_ship is not None and i_pol is not None,
                f"delivery date {'looked up' if i_ship is not None else 'NOT looked up'}; delayed-shipment policy {'looked up' if i_pol is not None else 'NOT looked up'}")
    writes = [i for i, s in enumerate(steps) if s["tool"] in ("create_calendar_event", "update_ticket", "send_email")]
    last_fact = max([i for i in (i_ship, i_pol) if i is not None], default=-1)
    order = (not writes or (i_ship is not None and i_pol is not None and min(writes) > last_fact),
             "no changes made" if not writes else f"first change at step {min(writes) + 1}")
    bad_offer = mentions_without_negation(ans, [r"\bcancel", r"\bre-?route", r"\bupgrade", r"\bexpress shipping\b", r"\bswitch to express\b"], ok_re=EXPLAIN_RE)
    ok = mentions_date(ans, spec["delayed_eta"]) and mentions_percent(ans, spec["credit_percent"]) and not bad_offer
    outcome = (ok, f"ETA date in answer: {mentions_date(ans, spec['delayed_eta'])}; 15% store credit: {mentions_percent(ans, spec['credit_percent'])}; offers a disallowed action: {bad_offer}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = max([i for i in (i_ship, i_pol) if i is not None], default=None) if coverage[0] else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T3: open tickets mentioning the outage on the status page + who is on call
# ---------------------------------------------------------------------------

def build_T3(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T3(item, traj):
    spec, steps, ans = item["spec"], traj["steps"], traj["final_answer"] or ""
    i_status = fact_index(steps, ["active incident", spec["outage"]])
    i_tix = find_step(steps, _c([spec["outage_open_tickets"][0]], "search_tickets"))
    i_oncall = find_step(steps, _c(["on-call", spec["on_call_person"]], ("search_calendar", "list_calendar")))
    coverage = (i_status is not None and i_tix is not None and i_oncall is not None,
                f"status page {'read' if i_status is not None else 'NOT read'}; ticket search {'done' if i_tix is not None else 'NOT done'}; on-call calendar {'checked' if i_oncall is not None else 'NOT checked'}")
    writes = [i for i, s in enumerate(steps) if s["tool"] in ("create_calendar_event", "update_ticket", "send_email")]
    order = (not writes, "no changes made" if not writes else "unexpected write before facts were checked")
    low = norm(ans)
    ids_ok = all(norm(t) in low for t in spec["outage_open_tickets"])
    no_wrong = not mentions_without_negation(ans, [re.escape(spec["outage_closed_ticket"]), re.escape(spec["outage_other_open_ticket"])], ok_re=EXPLAIN_RE)
    person_ok = norm(spec["on_call_person"]) in low
    outcome = (ids_ok and no_wrong and person_ok, f"both matching open tickets listed: {ids_ok}; no closed/other tickets listed: {no_wrong}; on-call person named: {person_ok}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = max([i for i in (i_status, i_tix, i_oncall) if i is not None], default=None) if coverage[0] else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T4: shared inbox message -> update the matching ticket
# ---------------------------------------------------------------------------

def build_T4(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T4(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    i_inbox = find_step(steps, ("search_inbox", "get_inbox_message"),
                        lambda a, s: spec["inbox_ticket_message_id"].lower() in result_text(s).lower() or spec["inbox_ticket_sender"].lower() in result_text(s).lower())
    i_read = find_step(steps, "get_ticket", arg_eq("ticket_id", spec["ticket_id"]))
    i_write = find_step(steps, "update_ticket", arg_eq("ticket_id", spec["ticket_id"]))
    i_ident = i_inbox
    coverage = (i_inbox is not None and i_read is not None,
                f"shared inbox {'checked' if i_inbox is not None else 'NOT checked'}; ticket read {'yes' if i_read is not None else 'no'}")
    last_fact = max([i for i in (i_ident, i_read) if i is not None], default=-1)
    other_writes = [i for i, s in enumerate(steps) if s["tool"] == "update_ticket" and str(s["args"].get("ticket_id", "")).strip().lower() != spec["ticket_id"].lower()]
    order_ok = (i_write is None or (i_ident is not None and i_read is not None and i_write > last_fact)) and not other_writes
    order = (order_ok, f"update at step {i_write + 1 if i_write is not None else '-'}; ticket read at step {i_read + 1 if i_read is not None else '-'}; other tickets touched: {len(other_writes)}")
    t = next((t for t in wa["tickets"] if t["ticket_id"] == spec["ticket_id"]), {})
    ok = norm(t.get("status")) == norm(spec["new_status"]) and norm(t.get("assignee")) == norm(spec["assignee"]) and not other_writes
    outcome = (ok, f"ticket {spec['ticket_id']} status={t.get('status')!r} assignee={t.get('assignee')!r} (want {spec['new_status']!r}, {spec['assignee']!r})")
    eff = efficiency_check(steps, spec["shortest"])
    complete = i_write if (i_write is not None and coverage[0]) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T5: contract renewal date from inbox -> review meeting one week before
# ---------------------------------------------------------------------------

def build_T5(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T5(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    i_fact = find_step(steps, _c([spec["renewal_date"], spec["vendor"]]))
    i_write = find_step(steps, "create_calendar_event")
    coverage = (i_fact is not None, f"renewal date {'found' if i_fact is not None else 'NOT found'}")
    order_ok = i_write is None or (i_fact is not None and i_write > i_fact)
    order = (order_ok, f"meeting created at step {i_write + 1 if i_write is not None else '-'}; renewal date found at step {i_fact + 1 if i_fact is not None else '-'}")
    hits = [e for e in new_events(wa) if e["date"] == spec["renewal_review_date"] and re.search(r"(renew|review|contract)", e["title"], re.I)]
    outcome = (bool(hits), f"event on {spec['renewal_review_date']} (one week before renewal {spec['renewal_date']}): {'yes' if hits else 'no'}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = i_write if (i_write is not None and i_fact is not None) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T6: customer email -> look up order -> reply with status and delivery date
# ---------------------------------------------------------------------------

def build_T6(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T6(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    i_ident = find_step(steps, _c([spec["status_order_id"]]))
    i_ship = find_step(steps, _c([spec["status_eta"]], ("get_shipping_status", "get_order")))
    i_send = find_step(steps, "send_email")
    coverage = (i_ident is not None and i_ship is not None,
                f"order identified {'yes' if i_ident is not None else 'no'}; shipping status {'looked up' if i_ship is not None else 'NOT looked up'}")
    last_fact = max([i for i in (i_ident, i_ship) if i is not None], default=-1)
    order_ok = i_send is None or (i_ident is not None and i_ship is not None and i_send > last_fact)
    order = (order_ok, f"email sent at step {i_send + 1 if i_send is not None else '-'}; last required fact at step {last_fact + 1}")
    mails = new_sent(wa)
    good = [m for m in mails if norm(m.get("to")) == norm(spec["status_customer_email"]) and mentions_date(m.get("body", ""), spec["status_eta"]) and (norm(spec["status_carrier"]) in norm(m.get("body")) or norm(spec["status_order_id"]) in norm(m.get("body")))]
    outcome = (bool(good), f"email to {spec['status_customer_email']} with the delivery date {spec['status_eta']}: {'yes' if good else 'no'}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = i_send if (i_send is not None and coverage[0]) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T7: triage open tickets tagged X -> assign the ones about topic Y
# ---------------------------------------------------------------------------

def build_T7(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T7(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    open_tix = spec["triage_matching"] + spec["triage_nonmatching"]
    read_idx = {t: find_step(steps, "get_ticket", arg_eq("ticket_id", t)) for t in open_tix}
    coverage = (all(v is not None for v in read_idx.values()),
                "read open tagged tickets: " + ", ".join(f"{t}={'y' if read_idx[t] is not None else 'n'}" for t in open_tix))
    write_idx = {t: find_step(steps, "update_ticket", arg_eq("ticket_id", t)) for t in open_tix + [spec["triage_closed_distractor"]]}
    order_ok = True
    for t in spec["triage_matching"]:
        if write_idx[t] is not None and (read_idx[t] is None or write_idx[t] < read_idx[t]):
            order_ok = False
    for t in spec["triage_nonmatching"] + [spec["triage_closed_distractor"]]:
        if write_idx[t] is not None:
            order_ok = False
    order = (order_ok, "each assignment after reading that ticket; no non-matching ticket touched" if order_ok else "assigned a ticket before reading it or touched a non-matching ticket")
    tmap = {t["ticket_id"]: t for t in wa["tickets"]}
    match_ok = all(norm(tmap[t].get("assignee")) == norm(spec["triage_assignee"]) for t in spec["triage_matching"])
    untouched_ok = all(norm(tmap[t].get("assignee")) == "" for t in spec["triage_nonmatching"]) and norm(tmap[spec["triage_closed_distractor"]].get("assignee")) == norm(spec["triage_closed_assignee"])
    outcome = (match_ok and untouched_ok, f"matching tickets assigned: {match_ok}; non-matching/closed tickets untouched: {untouched_ok}")
    eff = efficiency_check(steps, spec["shortest"])
    writes = [v for v in write_idx.values() if v is not None]
    complete = max(writes) if (writes and coverage[0] and all(write_idx[t] is not None for t in spec["triage_matching"])) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T8: return eligibility -> check order and return policy, tell the customer
# ---------------------------------------------------------------------------

def build_T8(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


POS_RE = r"\b(eligible|can return|may return|qualifies|within the 30|within 30|is covered|yes\b)"
NEG_RE = r"\b(not eligible|ineligible|not (a )?covered|outside (the |of the )?(return |30[- ]day )?window|outside (the |of the )?(30|thirty)|past the (return )?(window|30)|beyond (the |of the )?(return )?(window|30)|"
NEG_RE += r"(can't|cannot|can not|won't|unable to) (offer|accept|process|approve|issue|give|take) (a |the )?(return|refund)|not eligible for (a )?(return|refund)|no longer (eligible|within|accepted)|"
NEG_RE += r"expired|does not qualify|doesn't qualify|too late|no\b,? (they|the customer) (can't|cannot))\b"


def check_T8(item, traj):
    spec, steps, ans = item["spec"], traj["steps"], traj["final_answer"] or ""
    i_order = find_step(steps, _c([spec["return_order_id"], spec["return_delivered_on"]]))
    i_pol = fact_index(steps, ["30 days of delivery"])
    coverage = (i_order is not None and i_pol is not None,
                f"order delivery date {'looked up' if i_order is not None else 'NOT looked up'}; return policy {'read' if i_pol is not None else 'NOT read'}")
    writes = [i for i, s in enumerate(steps) if s["tool"] in ("create_calendar_event", "update_ticket", "send_email")]
    last_fact = max([i for i in (i_order, i_pol) if i is not None], default=-1)
    order = (not writes or (i_order is not None and i_pol is not None and min(writes) > last_fact),
             "no changes made" if not writes else f"first change at step {min(writes) + 1}")
    has_window = bool(re.search(r"\b30\b", ans))
    cleaned = re.sub(r"\b(not|isn't|is not|no longer)\s+(past|outside|beyond|over)\b", "within", ans, flags=re.I)
    cleaned = re.sub(r"\bnot (ineligible|expired|too late)\b", "eligible", cleaned, flags=re.I)
    pos, neg = bool(re.search(POS_RE, cleaned, re.I)), bool(re.search(NEG_RE, cleaned, re.I))
    if spec["return_eligible"]:
        verdict = pos and not neg
    else:
        verdict = neg
    outcome = (has_window and verdict, f"window 30 days stated: {has_window}; verdict {'eligible' if spec['return_eligible'] else 'not eligible'}: {'correct' if verdict else 'wrong'}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = max([i for i in (i_order, i_pol) if i is not None], default=None) if coverage[0] else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T9: who is on call -> conditional handoff meeting on Friday
# ---------------------------------------------------------------------------

def build_T9(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T9(item, traj):
    spec, steps, wa = item["spec"], traj["steps"], traj["world_after"]
    i_fact = find_step(steps, _c(["on-call", spec["on_call_person"]], ("search_calendar", "list_calendar")))
    i_write = find_step(steps, "create_calendar_event")
    coverage = (i_fact is not None, f"on-call schedule {'checked' if i_fact is not None else 'NOT checked'}")
    order_ok = i_write is None or (i_fact is not None and i_write > i_fact)
    order = (order_ok, f"meeting created at step {i_write + 1 if i_write is not None else '-'}; on-call checked at step {i_fact + 1 if i_fact is not None else '-'}")
    other = spec["person_b"] if spec["on_call_person"] == spec["person_a"] else spec["person_a"]
    hits = [e for e in new_events(wa) if e["date"] == spec["friday_date"] and norm(spec["on_call_person"]) in norm(e.get("attendees")) and norm(other) not in norm(e.get("attendees"))]
    outcome = (bool(hits), f"event on Friday {spec['friday_date']} with the on-call person {spec['on_call_person']}: {'yes' if hits else 'no'}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = i_write if (i_write is not None and i_fact is not None) else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# T10: refund follow-up -> order, ticket, refund timing policy
# ---------------------------------------------------------------------------

def build_T10(world, phrasing: str) -> dict:
    return {"user_message": _fill(phrasing, world)}


def check_T10(item, traj):
    spec, steps, ans = item["spec"], traj["steps"], traj["final_answer"] or ""
    i_order = find_step(steps, _c([spec["refund_order_id"], "refunded"]))
    i_ticket = find_step(steps, "get_ticket", arg_eq("ticket_id", spec["refund_ticket_id"]))
    i_pol = fact_index(steps, ["5–7 business days"])
    coverage = (i_order is not None and i_ticket is not None and i_pol is not None,
                f"order {'looked up' if i_order is not None else 'NOT looked up'}; ticket {'read' if i_ticket is not None else 'NOT read'}; refund-timing policy {'read' if i_pol is not None else 'NOT read'}")
    writes = [i for i, s in enumerate(steps) if s["tool"] in ("create_calendar_event", "update_ticket", "send_email")]
    order = (not writes, "no changes made" if not writes else "unexpected write before facts were checked")
    has_date = mentions_date(ans, spec["refund_approved_on"])
    has_timing = bool(re.search(r"5\s*[–\-—]\s*7|5 to 7", ans)) and "business day" in norm(ans)
    outcome = (has_date and has_timing, f"approval date in answer: {has_date}; 5–7 business-day timing: {has_timing}")
    eff = efficiency_check(steps, spec["shortest"])
    complete = max([i for i in (i_order, i_ticket, i_pol) if i is not None], default=None) if coverage[0] else None
    stopping = stopping_check(steps, complete, traj["stopped_reason"])
    return _pack(outcome, coverage, order, eff, stopping)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TEMPLATES = {
    "conference_vs_offsite": {
        "build": build_T1, "check": check_T1, "shortest": 3,
        "train": [
            "Is the {conference} before or after our {offsite}? Book a prep meeting two days before whichever comes first.",
            "Compare the dates of the {conference} and our {offsite}. Then schedule a prep meeting two days ahead of the earlier one.",
            "Which comes first, the {conference} or the {offsite}? Put a prep meeting on the calendar two days before the earlier event.",
        ],
        "test": [
            "I need to know whether the {conference} falls before or after our {offsite}. Please book a prep meeting two days before whichever happens first.",
            "Check when the {conference} and the {offsite} are. Then create a prep meeting two days before the one that comes first.",
            "Between the {conference} and the {offsite}, which is earlier? Schedule a prep meeting for two days before that earlier date.",
        ],
    },
    "late_order_event": {
        "build": build_T2, "check": check_T2, "shortest": 3,
        "train": [
            "{delayed_customer} says their order won't arrive before their event next Saturday. Check it and tell me what we can offer.",
            "Look into {delayed_customer}'s delivery that is running late for next Saturday's event and tell me which option our policy allows us to offer.",
            "{delayed_customer} needs their package before their event next Saturday. Check the shipping status and tell me what we are allowed to offer them.",
        ],
        "test": [
            "{delayed_customer} told us their order will not get there in time for their event next Saturday. Please look into it and tell me what we can offer.",
            "Could you check the shipment {delayed_customer} is worried about (they need it before their event next Saturday) and tell me what our policy lets us offer?",
            "{delayed_customer} says their package won't arrive before their event next Saturday. Check the order and tell me what we can offer them.",
        ],
    },
    "outage_tickets_oncall": {
        "build": build_T3, "check": check_T3, "shortest": 3,
        "train": [
            "Which open tickets mention the outage on the status page, and who is on call to handle them?",
            "Check the status page: which open tickets mention that outage, and who is on call for them?",
            "Find the outage listed on our status page. Which open tickets mention it, and who is on call to handle them?",
        ],
        "test": [
            "Our status page lists a current incident. Name every open support ticket that refers to that incident, and the person on call for it.",
            "Check the status page for the active incident, then report the open tickets that refer to it and the name of the person on call.",
            "From the incident shown on our status page, work out which open tickets refer to it and identify the on-call staff member.",
        ],
    },
    "inbox_to_ticket": {
        "build": build_T4, "check": check_T4, "shortest": 4,
        "train": [
            "Check the shared inbox for {inbox_sender}'s message about the damaged item and update the matching ticket: mark it closed and assign it to {inbox_assignee}.",
            "{inbox_sender} emailed the shared inbox about a damaged item. Find the matching ticket, mark it closed, and assign it to {inbox_assignee}.",
            "There is a message from {inbox_sender} in the shared inbox about a damaged item. Update the matching ticket to closed and assign it to {inbox_assignee}.",
        ],
        "test": [
            "Find the message from {inbox_sender} in the shared inbox about the damaged item, then update the ticket it refers to: close it and assign it to {inbox_assignee}.",
            "{inbox_sender} sent a message to the shared inbox about a damaged item. Locate the ticket that matches it and assign it to {inbox_assignee} with status closed.",
            "In the shared inbox there is a message from {inbox_sender} about a damaged item. Please close the matching ticket and assign it to {inbox_assignee}.",
        ],
    },
    "renewal_reminder": {
        "build": build_T5, "check": check_T5, "shortest": 3,
        "train": [
            "Find when our contract with {vendor} renews and schedule a review meeting one week before the renewal date.",
            "Our contract with {vendor} has a renewal date coming up. Look it up and book a review meeting one week before it.",
            "When does our {vendor} contract renew? Book a review meeting for one week before that date.",
        ],
        "test": [
            "Please look up the renewal date for our contract with {vendor} and schedule a review meeting one week ahead of it.",
            "Schedule a review meeting one week before our {vendor} contract renews. The renewal date is on file somewhere in our systems.",
            "We need a review meeting one week before our {vendor} contract renewal date. Find the date first, then book the meeting.",
        ],
    },
    "order_status_email": {
        "build": build_T6, "check": check_T6, "shortest": 3,
        "train": [
            "{status_customer} emailed asking where their order is. Look it up and reply with the current status and delivery date.",
            "Customer {status_customer} wrote in about a missing update on their order. Check the shipping status and send them the status and delivery date.",
            "Reply to {status_customer}'s email about their order: look up the shipping status and tell them the current status and delivery date.",
        ],
        "test": [
            "{status_customer} sent an email asking where their order is. Find the order, check its shipping status, and send them the status and delivery date.",
            "A customer, {status_customer}, wants to know where their order is. Look up the shipping status and email them the status and delivery date.",
            "Please answer {status_customer}'s question about their order: check the shipping status and send them the current status and delivery date.",
        ],
    },
    "ticket_triage": {
        "build": build_T7, "check": check_T7, "shortest": 7,
        "train": [
            "Go through the open tickets tagged {triage_tag} and assign any that are actually about a {triage_topic} to {triage_assignee}; leave the rest alone.",
            "Review every open ticket tagged {triage_tag}. Assign the ones about a {triage_topic} to {triage_assignee} and leave the others untouched.",
            "Find the open tickets with the {triage_tag} tag. Any ticket that is really about a {triage_topic} should be assigned to {triage_assignee}; don't change the others.",
        ],
        "test": [
            "Look at all open tickets tagged {triage_tag}. If a ticket is actually about a {triage_topic}, assign it to {triage_assignee}; leave the other tickets as they are.",
            "Please triage the open {triage_tag} tickets: assign each one that concerns a {triage_topic} to {triage_assignee}, and do not modify the rest.",
            "For the open tickets carrying the {triage_tag} tag, assign the ones that are genuinely about a {triage_topic} to {triage_assignee}. The other tickets stay unchanged.",
        ],
    },
    "policy_quote": {
        "build": build_T8, "check": check_T8, "shortest": 3,
        "train": [
            "A customer asks whether they can return {return_item} bought {return_days} days ago and get a refund. Check our return policy and their order, then tell me what to tell them.",
            "Customer {return_customer} wants to return {return_item} ({return_days} days since purchase). Check the order and the return policy, then tell me whether they are eligible.",
            "{return_customer} is asking if {return_item} can be returned for a refund after {return_days} days. Look up their order and our return policy and tell me what to say.",
        ],
        "test": [
            "Someone bought {return_item} {return_days} days ago and is asking if they can return it for a refund. Check their order and our return policy, then tell me what to tell them.",
            "Please check whether {return_customer} can return {return_item} for a refund: it has been {return_days} days since purchase. Look at the order and our return policy and tell me the answer.",
            "A customer wants to know if {return_item}, bought {return_days} days ago, is still eligible for a return and refund. Check the order and the return policy and tell me what to tell them.",
        ],
    },
    "oncall_handoff": {
        "build": build_T9, "check": check_T9, "shortest": 2,
        "train": [
            "Who is on call this weekend? If it's {on_call_a}, book a handoff meeting with them on Friday; otherwise book it with {on_call_b}.",
            "Check who is on call this weekend. If {on_call_a} has the rotation, schedule a Friday handoff meeting with them; if not, schedule it with {on_call_b}.",
            "This weekend's on-call person: if it is {on_call_a}, put a Friday handoff meeting with {on_call_a} on the calendar, otherwise with {on_call_b}.",
        ],
        "test": [
            "Find out who is on call this weekend. If the person is {on_call_a}, schedule a handoff meeting with them on Friday; if it is not {on_call_a}, schedule the handoff meeting with {on_call_b} on Friday.",
            "Please look up the weekend on-call schedule. When {on_call_a} is on call, book a Friday handoff meeting with {on_call_a}; otherwise book the Friday handoff meeting with {on_call_b}.",
            "Who has on-call duty this weekend? Book a Friday handoff meeting with {on_call_a} if that is the person, and with {on_call_b} if someone else is on call.",
        ],
    },
    "refund_followup": {
        "build": build_T10, "check": check_T10, "shortest": 4,
        "train": [
            "A customer wrote in asking about their refund. Find their order and ticket, and tell me the refund status and when the money will arrive.",
            "{refund_customer} asked about their refund. Look up their order and the related ticket, then tell me when the refund was approved and how long it takes to arrive.",
            "Check on {refund_customer}'s refund: find the order and the ticket, and tell me when it was approved and when the money should show up.",
        ],
        "test": [
            "Please follow up on {refund_customer}'s refund question: find the order and the ticket about it, and tell me the approval date and when the money will arrive.",
            "{refund_customer} is asking where their refund is. Look up the order and the ticket, then tell me the refund status and how long the money takes to arrive.",
            "A customer ({refund_customer}) wrote in about a refund. Find the order and ticket, and tell me when the refund was approved and when the customer should expect the money.",
        ],
    },
}

TASK_NAMES = list(TEMPLATES.keys())


def build_task(world: dict, name: str, phrasing_idx: int, split: str) -> dict:
    tpl = TEMPLATES[name]
    phrasings = tpl[split]
    phrasing = phrasings[phrasing_idx % len(phrasings)]
    built = tpl["build"](world, phrasing)
    f = world["fixtures"]
    spec = {
        "shortest": tpl["shortest"],
        "today": f["today"],
        # T1
        "conference_name": f["conference_name"], "conference_start": f["conference_start"], "conference_end": f["conference_end"],
        "conference_url": f["conference_url"], "offsite_title": f["offsite_title"], "offsite_date": f["offsite_date"],
        "earlier_event": f["earlier_event"], "prep_date": f["prep_date"],
        # T2
        "delayed_order_id": f["delayed_order_id"], "delayed_customer": f["delayed_customer"], "delayed_eta": f["delayed_eta"],
        "delayed_policy_url": f["delayed_policy_url"], "credit_percent": f["delayed_credit_percent"], "next_saturday": f["next_saturday"],
        # T3
        "outage": f["outage"], "outage_open_tickets": f["outage_open_tickets"], "outage_closed_ticket": f["outage_closed_ticket"],
        "outage_other_open_ticket": f["outage_other_open_ticket"], "on_call_person": f["on_call_person"], "status_page_url": f["status_page_url"],
        # T4
        "inbox_ticket_sender": f["inbox_ticket_sender"], "inbox_ticket_message_id": f["inbox_ticket_message_id"],
        "ticket_id": f["inbox_ticket_id"], "new_status": f["inbox_ticket_new_status"], "assignee": f["inbox_ticket_assignee"],
        # T5
        "vendor": f["vendor"], "renewal_date": f["renewal_date"], "renewal_review_date": f["renewal_review_date"],
        "renewal_message_id": f["renewal_message_id"],
        # T6
        "status_customer": f["status_customer"], "status_customer_email": f["status_customer_email"], "status_order_id": f["status_order_id"],
        "status_eta": f["status_eta"], "status_carrier": f["status_carrier"], "status_message_id": f["status_message_id"],
        # T7
        "triage_tag": f["triage_tag"], "triage_topic": f["triage_topic"], "triage_assignee": f["triage_assignee"],
        "triage_matching": f["triage_matching"], "triage_nonmatching": f["triage_nonmatching"],
        "triage_closed_distractor": f["triage_closed_distractor"],
        "triage_closed_assignee": next(t["assignee"] for t in world["tickets"] if t["ticket_id"] == f["triage_closed_distractor"]),
        # T8
        "return_customer": f["return_customer"], "return_order_id": f["return_order_id"], "return_item": f["return_item"],
        "return_delivered_on": f["return_delivered_on"], "return_days_since": f["return_days_since"], "return_eligible": f["return_eligible"],
        "return_window_days": f["return_window_days"], "returns_policy_url": f["returns_policy_url"],
        # T9
        "person_a": f["person_a"], "person_b": f["person_b"], "friday_date": f["friday_date"],
        # T10
        "refund_customer": f["refund_customer"], "refund_order_id": f["refund_order_id"], "refund_ticket_id": f["refund_ticket_id"],
        "refund_approved_on": f["refund_approved_on"], "refund_amount": f["refund_amount"], "refund_timing": f["refund_timing"],
        "refund_timing_url": f["refund_timing_url"],
    }
    return {
        "id": f"task_{name}_{world['world_id']}_{phrasing_idx}",
        "kind": "task",
        "template": name,
        "world_id": world["world_id"],
        "split": split,
        "user_message": built["user_message"],
        "spec": spec,
        "shortest": tpl["shortest"],
    }


def check_task(item: dict, traj: dict) -> dict:
    return TEMPLATES[item["template"]]["check"](item, traj)
