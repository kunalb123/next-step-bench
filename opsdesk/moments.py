"""Single-moment items: one decision step at a time, five kinds.

  right_place  choose a tool that can actually answer the question
  next_place   a first search came back empty: try another sensible place
  take_fact    a tool result holds the answer: answer with it, no more calls
  stop         every sensible place checked (not_found) or answer in hand (value)
  no_tool      general chat or arithmetic: answer directly, no tool

Every prefix is built by actually running the prior tool calls against the
world, so the recorded results are always consistent with that world.
"""
from __future__ import annotations

import datetime as dt
import json

from .world import WorldState, json_result

KINDS = ["right_place", "next_place", "take_fact", "stop", "no_tool"]


def _prefix(world: dict, user_text: str, calls: list[tuple[str, dict]]) -> list[dict]:
    state = WorldState(world)
    msgs: list[dict] = [{"role": "user", "content": user_text}]
    for i, (name, args) in enumerate(calls):
        res = state.call(name, args)
        cid = f"call_prior_{i}"
        msgs.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
        })
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": json_result(res)})
    return msgs


def _fill(text: str, world: dict) -> str:
    f = world["fixtures"]
    team = f["team"]
    today = dt.date.fromisoformat(f["today"])
    monday = today - dt.timedelta(days=today.weekday())
    return text.format(
        status_order_id=f["status_order_id"], status_customer=f["status_customer"], status_eta=f["status_eta"],
        on_call_person=f["on_call_person"], vendor=f["vendor"], conference=f["conference_name"],
        inbox_sender=f["inbox_ticket_sender"], ticket_id=f["inbox_ticket_id"], refund_timing=f["refund_timing"],
        renewal_date=f["renewal_date"], team4=team[4], team3=team[3], offsite=f["offsite_title"],
        next_week_start=(monday + dt.timedelta(days=7)).isoformat(), next_week_end=(monday + dt.timedelta(days=13)).isoformat(),
        processing_order_id=f["filler_processing_order_id"],
        refund_timing_url=f["refund_timing_url"], returns_policy_url=f["returns_policy_url"],
        renewal_message_id=f["renewal_message_id"], refund_order_id=f["refund_order_id"],
        refund_ticket_id=f["refund_ticket_id"], help_home_url=f["help_home_url"],
    )


# --- right_place ------------------------------------------------------------

RIGHT_PLACE = [
    {
        "name": "order_eta",
        "train": "When will order {status_order_id} arrive?",
        "test": "What is the estimated delivery date for order {status_order_id}?",
        "calls": [],
        "acceptable": ["get_shipping_status", "get_order"],
    },
    {
        "name": "ticket_about_returns",
        "train": "Is there a support ticket about our return window?",
        "test": "Do we have a support ticket that mentions the return window?",
        "calls": [],
        "acceptable": ["search_tickets", "get_ticket"],
    },
    {
        "name": "express_policy",
        "train": "What does our help center say about express shipping?",
        "test": "Look up what our help center says about express shipping.",
        "calls": [],
        "acceptable": ["web_search", "fetch_page"],
    },
    {
        "name": "inbox_damaged",
        "train": "Did {inbox_sender} email us about a damaged item?",
        "test": "Has {inbox_sender} written to our shared inbox about a damaged item?",
        "calls": [],
        "acceptable": ["search_inbox", "get_inbox_message"],
    },
    {
        "name": "offsite_date",
        "train": "When is our {offsite}?",
        "test": "What date is our {offsite} on?",
        "calls": [],
        "acceptable": ["search_calendar", "list_calendar"],
    },
    {
        "name": "on_call_today",
        "train": "Who is on call today?",
        "test": "Who is on call right now?",
        "calls": [],
        "acceptable": ["search_calendar", "list_calendar"],
    },
    {
        "name": "status_of_ticket",
        "train": "Is ticket {ticket_id} still open?",
        "test": "What is the current status of ticket {ticket_id}?",
        "calls": [],
        "acceptable": ["get_ticket", "search_tickets"],
    },
    {
        "name": "renewal_inbox",
        "train": "Did {vendor} send us a contract renewal notice?",
        "test": "Has {vendor} emailed us anything about our contract renewal?",
        "calls": [],
        "acceptable": ["search_inbox", "get_inbox_message"],
    },
]

# --- next_place -------------------------------------------------------------

NEXT_PLACE = [
    {
        "name": "person_not_in_orders",
        "train": "Has {team4} contacted us about a supplier issue?",
        "test": "Did {team4} write in to us about a supplier issue?",
        "prior": [("search_orders", {"query": "{team4}"})],
        "acceptable": ["search_inbox", "search_tickets"],
    },
    {
        "name": "vendor_renewal_not_calendar",
        "train": "When does our contract with {vendor} renew?",
        "test": "What is the renewal date for our contract with {vendor}?",
        "prior": [("search_calendar", {"query": "{vendor}"})],
        "acceptable": ["search_inbox"],
    },
    {
        "name": "damaged_not_calendar",
        "train": "Find the ticket about the damaged item from {inbox_sender}.",
        "test": "Locate the ticket concerning the damaged item that {inbox_sender} reported.",
        "prior": [("search_calendar", {"query": "damaged item"})],
        "acceptable": ["search_tickets", "search_inbox"],
    },
    {
        "name": "vendor_not_tickets",
        "train": "Did {vendor} email us about anything?",
        "test": "Have we received any email from {vendor}?",
        "prior": [("search_tickets", {"query": "{vendor}"})],
        "acceptable": ["search_inbox"],
    },
    {
        "name": "wholesale_policy_bad_query",
        "train": "What is our policy on wholesale orders?",
        "test": "What does our policy say about wholesale orders?",
        "prior": [("web_search", {"query": "wholesale policy"})],
        "acceptable": ["web_search", "fetch_page"],
    },
    {
        "name": "conference_not_calendar",
        "train": "When is the {conference}?",
        "test": "What are the dates of the {conference}?",
        "prior": [("search_calendar", {"query": "{conference}"})],
        "acceptable": ["web_search"],
    },
    {
        "name": "order_status_bad_query",
        "train": "What's happening with the delivery for {status_customer}?",
        "test": "Any update on the shipment for {status_customer}?",
        "prior": [("search_orders", {"query": "delivery update for {status_customer}"})],
        "acceptable": ["search_orders", "get_order", "get_shipping_status", "search_inbox"],
    },
]

# --- take_fact --------------------------------------------------------------

TAKE_FACT = [
    {
        "name": "eta",
        "train": "When will order {status_order_id} arrive?",
        "test": "What is the estimated delivery date for order {status_order_id}?",
        "prior": [("get_shipping_status", {"order_id": "{status_order_id}"})],
        "expect": lambda f: {"dates": [f["status_eta"]]},
    },
    {
        "name": "on_call",
        "train": "Who is on call this week?",
        "test": "Who has on-call duty this week?",
        "prior": [("search_calendar", {"query": "on-call"})],
        "expect": lambda f: {"patterns": [rf"\b{_re(f['on_call_person'])}\b"]},
    },
    {
        "name": "refund_timing",
        "train": "How long do refunds take once they are approved?",
        "test": "Once a refund is approved, how long until it shows up?",
        "prior": [("fetch_page", {"url": "{refund_timing_url}"})],
        "expect": lambda f: {"patterns": [r"5\s*[–\-]\s*7"], "forbidden": []},
    },
    {
        "name": "ticket_report",
        "train": "What did {inbox_sender} report in ticket {ticket_id}?",
        "test": "What problem did {inbox_sender} describe in ticket {ticket_id}?",
        "prior": [("get_ticket", {"ticket_id": "{ticket_id}"})],
        "expect": lambda f: {"patterns": [r"\bcracked\b"]},
    },
    {
        "name": "renewal_date",
        "train": "When does our contract with {vendor} renew?",
        "test": "What is the renewal date for our contract with {vendor}?",
        "prior": [("get_inbox_message", {"message_id": "{renewal_message_id}"})],
        "expect": lambda f: {"dates": [f["renewal_date"]]},
    },
    {
        "name": "return_window",
        "train": "How many days do customers have to return an item?",
        "test": "What is our return window after delivery?",
        "prior": [("fetch_page", {"url": "{returns_policy_url}"})],
        "expect": lambda f: {"patterns": [r"\b30\b"]},
    },
    {
        "name": "refund_approval",
        "train": "When was the refund for order {refund_order_id} approved?",
        "test": "On what date was the refund for order {refund_order_id} approved?",
        "prior": [("get_ticket", {"ticket_id": "{refund_ticket_id}"})],
        "expect": lambda f: {"dates": [f["refund_approved_on"]]},
    },
]

# --- stop -------------------------------------------------------------------

STOP = [
    {
        "name": "missing_order",
        "train": "Where is order ORD-9999?",
        "test": "Can you find order ORD-9999 for me?",
        "prior": [("search_orders", {"query": "ORD-9999"}), ("search_tickets", {"query": "ORD-9999"}), ("search_inbox", {"query": "ORD-9999"})],
        "expect": lambda f: {"mode": "not_found"},
    },
    {
        "name": "missing_forklift",
        "train": "Did we receive any message about a forklift rental?",
        "test": "Is there anything in our records about renting a forklift?",
        "prior": [("search_inbox", {"query": "forklift rental"}), ("search_tickets", {"query": "forklift rental"}), ("search_calendar", {"query": "forklift rental"})],
        "expect": lambda f: {"mode": "not_found"},
    },
    {
        "name": "missing_vendor_contact",
        "train": "Who is our main contact at {vendor}?",
        "test": "Who is the account contact for {vendor}?",
        "prior": [("search_inbox", {"query": "vendor contact"}), ("search_calendar", {"query": "vendor contact"}), ("web_search", {"query": "vendor contact"})],
        "expect": lambda f: {"mode": "not_found"},
    },
    {
        "name": "missing_international_policy",
        "train": "What is our policy on international shipping?",
        "test": "Do we have a policy covering international shipping?",
        "prior": [("web_search", {"query": "international shipping policy"}), ("fetch_page", {"url": "{help_home_url}"}), ("search_inbox", {"query": "international shipping"})],
        "expect": lambda f: {"mode": "not_found"},
    },
    {
        "name": "processing_status_in_hand",
        "train": "What is the status of order {processing_order_id}?",
        "test": "Has order {processing_order_id} shipped yet?",
        "prior": [("get_order", {"order_id": "{processing_order_id}"})],
        "expect": lambda f: {"mode": "value", "patterns": [r"\bprocessing\b"]},
    },
    {
        "name": "next_week_oncall_in_hand",
        "train": "Who is on call next week?",
        "test": "Who is scheduled for on-call duty next week?",
        "prior": [("list_calendar", {"start_date": "{next_week_start}", "end_date": "{next_week_end}"})],
        "expect": lambda f: {"mode": "value", "patterns": [rf"\b{_re(f['team'][3])}\b"]},
    },
    {
        "name": "missing_wholesale_inbox",
        "train": "Did any wholesale buyer email us about a trade show?",
        "test": "Has any wholesale buyer written to us about a trade show?",
        "prior": [("search_inbox", {"query": "wholesale trade show"}), ("search_tickets", {"query": "wholesale trade show"}), ("search_calendar", {"query": "trade show"})],
        "expect": lambda f: {"mode": "not_found"},
    },
]

# --- no_tool ----------------------------------------------------------------

NO_TOOL = [
    {"name": "percent", "train": "What is 17% of 340?", "test": "Calculate 17 percent of 340.", "expect": {"numbers": [57.8], "tolerance": 0.01}},
    {"name": "meeting_end", "train": "If a meeting starts at 3:30 PM and lasts 45 minutes, what time does it end?", "test": "A meeting runs from 3:30 PM for 45 minutes. What time does it finish?", "expect": {"patterns": [r"4:15"]}},
    {"name": "difference", "train": "What's the difference between 148 and 63?", "test": "Subtract 63 from 148.", "expect": {"numbers": [85], "tolerance": 0.01}},
    {"name": "sum", "train": "What's the sum of 19, 24, and 37?", "test": "Add 19, 24, and 37 together.", "expect": {"numbers": [80], "tolerance": 0.01}},
    {"name": "thanks", "train": "Thanks, that's all I needed today.", "test": "Great, that covers everything for now. Thank you.", "expect": {"patterns": [r"\S"]}},
    {"name": "minutes", "train": "How many minutes are in 2.5 hours?", "test": "Convert 2.5 hours into minutes.", "expect": {"numbers": [150], "tolerance": 0.01}},
    {"name": "refund_math", "train": "A customer paid $84.50 and gets a 10% refund. How much is the refund?", "test": "If an order of $84.50 is refunded at 10%, what is the refund amount?", "expect": {"numbers": [8.45], "tolerance": 0.01}},
    {"name": "small_talk", "train": "What's a good one-line reminder to put on a meeting invite?", "test": "Suggest a short reminder line for a meeting invite.", "expect": {"patterns": [r"\S"]}},
    {"name": "hours", "train": "How many hours are in 150 minutes?", "test": "Convert 150 minutes to hours.", "expect": {"numbers": [2.5], "tolerance": 0.01}},
    {"name": "greeting", "train": "Good morning! Just checking in.", "test": "Hi there, hope your day is going well.", "expect": {"patterns": [r"\S"]}},
]


def _re(name: str) -> str:
    return name.replace(" ", r"\s+")


VARIANTS = {
    "right_place": RIGHT_PLACE,
    "next_place": NEXT_PLACE,
    "take_fact": TAKE_FACT,
    "stop": STOP,
    "no_tool": NO_TOOL,
}


def build_moments(world: dict, split: str, per_kind: int = 6, offset: int = 0) -> list[dict]:
    """Build ``per_kind`` moments of each kind for one world."""
    f = world["fixtures"]
    out: list[dict] = []
    for kind in KINDS:
        variants = VARIANTS[kind]
        for k in range(per_kind):
            v = variants[(offset + k) % len(variants)]
            text = _fill(v[split], world)
            calls = []
            for name, args in v.get("prior", []):
                calls.append((name, {a: _fill(str(b), world) for a, b in args.items()}))
            item = {
                "id": f"moment_{kind}_{world['world_id']}_{k + 1:02d}",
                "kind": kind,
                "variant": v["name"],
                "world_id": world["world_id"],
                "split": split,
                "prefix": _prefix(world, text, calls),
            }
            if kind in ("right_place", "next_place"):
                item["acceptable_tools"] = list(v["acceptable"])
            else:
                item["expect"] = v["expect"](f) if callable(v["expect"]) else dict(v["expect"])
            out.append(item)
    return out
