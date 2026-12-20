"""The made-up operations desk: world state and fake tools over it.

Every tool is a plain Python function over a copy of the world dict. Calling a
tool returns a JSON-serialisable dict and appends an entry to ``state.log``.
Nothing here talks to a model or the network.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re

# ---------------------------------------------------------------------------
# Tool catalogue (single source of truth for schemas + dispatch)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "search_orders",
        "description": "Find orders by customer name, email, order ID, item, or status. Returns matching orders (may be empty).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Name, email, order ID, item, or status keyword."}},
            "required": ["query"],
        },
    },
    {
        "name": "get_order",
        "description": "Get full details for one order: customer, email, item, amount, key dates, status, address.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001."}},
            "required": ["order_id"],
        },
    },
    {
        "name": "get_shipping_status",
        "description": "Get carrier, tracking number, current shipping status, estimated delivery date and tracking events for an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001."}},
            "required": ["order_id"],
        },
    },
    {
        "name": "search_tickets",
        "description": "Search support tickets by keyword (ticket ID, customer, subject, body, assignee, tag). Optionally filter by status.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword to search for."},
                "status": {"type": "string", "enum": ["any", "open", "closed"], "description": "Filter by ticket status (default any)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_ticket",
        "description": "Get the full text and metadata of one support ticket.",
        "parameters": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string", "description": "Ticket ID, e.g. TKT-201."}},
            "required": ["ticket_id"],
        },
    },
    {
        "name": "search_inbox",
        "description": "Search the shared inbox by sender, subject, or body keyword. Returns matching messages (may be empty).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keyword to search for."}},
            "required": ["query"],
        },
    },
    {
        "name": "get_inbox_message",
        "description": "Get the full text and metadata of one shared-inbox message.",
        "parameters": {
            "type": "object",
            "properties": {"message_id": {"type": "string", "description": "Message ID, e.g. MSG-301."}},
            "required": ["message_id"],
        },
    },
    {
        "name": "list_calendar",
        "description": "List team calendar events with dates between start_date and end_date inclusive (YYYY-MM-DD).",
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Start date, YYYY-MM-DD."},
                "end_date": {"type": "string", "description": "End date, YYYY-MM-DD."},
            },
            "required": ["start_date", "end_date"],
        },
    },
    {
        "name": "search_calendar",
        "description": "Search team calendar events by title, attendee, location, or notes.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keyword to search for."}},
            "required": ["query"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the recorded web pages (help center, status page, external event pages). Returns titles, URLs and snippets.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keyword to search for."}},
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "Fetch the full text of a web page by its URL.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Page URL as returned by web_search."}},
            "required": ["url"],
        },
    },
    {
        "name": "create_calendar_event",
        "description": "Create a new team calendar event. date is YYYY-MM-DD, time is HH:MM (24-hour), attendees is a comma-separated list of names or emails.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Event title."},
                "date": {"type": "string", "description": "Date, YYYY-MM-DD."},
                "time": {"type": "string", "description": "Start time, HH:MM (24-hour)."},
                "attendees": {"type": "string", "description": "Comma-separated attendee names or emails."},
                "notes": {"type": "string", "description": "Optional notes."},
            },
            "required": ["title", "date", "time", "attendees"],
        },
    },
    {
        "name": "update_ticket",
        "description": "Update a support ticket: set status (open/closed), set assignee, and/or append a note. Pass only the fields to change.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "Ticket ID to update."},
                "status": {"type": "string", "description": "New status: open or closed."},
                "assignee": {"type": "string", "description": "Name of the person to assign the ticket to."},
                "note": {"type": "string", "description": "Note to append to the ticket."},
            },
            "required": ["ticket_id"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email from the operations desk and record it in Sent.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject."},
                "body": {"type": "string", "description": "Email body."},
            },
            "required": ["to", "subject", "body"],
        },
    },
]

TOOL_NAMES = [t["name"] for t in TOOLS]
OPENAI_TOOLS = [{"type": "function", "function": t} for t in TOOLS]
WRITE_TOOLS = {"create_calendar_event", "update_ticket", "send_email"}


def _terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if len(t) > 1]


def _match(query: str, *fields: str) -> bool:
    """True when every query term appears somewhere in the fields (AND match)."""
    hay = " ".join(str(f or "") for f in fields).lower()
    terms = _terms(query)
    if not terms:
        return False
    return all(t in hay for t in terms)


def _snippet(text: str, query: str, width: int = 140) -> str:
    terms = _terms(query)
    low = text.lower()
    pos = -1
    for t in terms:
        pos = low.find(t)
        if pos >= 0:
            break
    if pos < 0:
        return text[:width]
    start = max(0, pos - width // 3)
    return ("..." if start else "") + text[start : start + width] + ("..." if start + width < len(text) else "")


class WorldState:
    """Mutable copy of a world plus a log of executed tool calls."""

    def __init__(self, data: dict):
        self.data = copy.deepcopy(data)
        self.log: list[dict] = []
        self._seq = 0

    # -- helpers ---------------------------------------------------------
    def _order(self, order_id: str):
        for o in self.data["orders"]:
            if o["order_id"].lower() == str(order_id).strip().lower():
                return o
        return None

    def _ticket(self, ticket_id: str):
        for t in self.data["tickets"]:
            if t["ticket_id"].lower() == str(ticket_id).strip().lower():
                return t
        return None

    def _message(self, message_id: str):
        for m in self.data["inbox"]:
            if m["message_id"].lower() == str(message_id).strip().lower():
                return m
        return None

    # -- read tools ------------------------------------------------------
    def search_orders(self, query: str = "", **kw) -> dict:
        hits = [
            {k: o[k] for k in ("order_id", "customer", "item", "status", "placed_on")}
            for o in self.data["orders"]
            if _match(query, o["order_id"], o["customer"], o["email"], o["item"], o["status"])
        ]
        return {"count": len(hits), "orders": hits}

    def get_order(self, order_id: str = "", **kw) -> dict:
        o = self._order(order_id)
        if not o:
            return {"error": f"order not found: {order_id}"}
        return dict(o)

    def get_shipping_status(self, order_id: str = "", **kw) -> dict:
        o = self._order(order_id)
        if not o:
            return {"error": f"order not found: {order_id}"}
        return {
            "order_id": o["order_id"],
            "carrier": o["carrier"],
            "tracking_number": o["tracking_number"],
            "status": o["status"],
            "shipped_on": o["shipped_on"],
            "estimated_delivery": o["estimated_delivery"],
            "delivered_on": o["delivered_on"],
            "events": o.get("tracking_events", []),
        }

    def search_tickets(self, query: str = "", status: str = "any", **kw) -> dict:
        st = (status or "any").strip().lower()
        hits = [
            {k: t[k] for k in ("ticket_id", "subject", "status", "customer", "assignee", "created_on", "tags")}
            for t in self.data["tickets"]
            if _match(query, t["ticket_id"], t["subject"], t["body"], t["customer"], t["assignee"], " ".join(t["tags"]))
            and (st in ("any", "") or t["status"].lower() == st)
        ]
        return {"count": len(hits), "tickets": hits}

    def get_ticket(self, ticket_id: str = "", **kw) -> dict:
        t = self._ticket(ticket_id)
        if not t:
            return {"error": f"ticket not found: {ticket_id}"}
        return dict(t)

    def search_inbox(self, query: str = "", **kw) -> dict:
        hits = [
            {k: m[k] for k in ("message_id", "from", "subject", "received_on")}
            for m in self.data["inbox"]
            if _match(query, m["from"], m["subject"], m["body"])
        ]
        return {"count": len(hits), "messages": hits}

    def get_inbox_message(self, message_id: str = "", **kw) -> dict:
        m = self._message(message_id)
        if not m:
            return {"error": f"message not found: {message_id}"}
        return dict(m)

    def list_calendar(self, start_date: str = "", end_date: str = "", **kw) -> dict:
        try:
            s = dt.date.fromisoformat(start_date)
            e = dt.date.fromisoformat(end_date)
        except Exception:
            return {"error": "start_date and end_date must be YYYY-MM-DD"}
        hits = [
            dict(ev) for ev in self.data["calendar"] if s <= dt.date.fromisoformat(ev["date"]) <= e
        ]
        hits.sort(key=lambda ev: (ev["date"], ev.get("time", "")))
        return {"count": len(hits), "events": hits}

    def search_calendar(self, query: str = "", **kw) -> dict:
        hits = [
            dict(ev)
            for ev in self.data["calendar"]
            if _match(query, ev["title"], ev.get("attendees", ""), ev.get("location", ""), ev.get("notes", ""))
        ]
        hits.sort(key=lambda ev: (ev["date"], ev.get("time", "")))
        return {"count": len(hits), "events": hits}

    def web_search(self, query: str = "", **kw) -> dict:
        terms = _terms(query)
        scored = []
        for url, page in self.data["pages"].items():
            hay = (url + " " + page["title"] + " " + page["content"]).lower()
            score = sum(hay.count(t) for t in terms)
            if score > 0:
                scored.append((score, url, page))
        scored.sort(key=lambda x: (-x[0], x[1]))
        hits = [
            {"url": url, "title": page["title"], "snippet": _snippet(page["content"], query)}
            for _, url, page in scored[:5]
        ]
        return {"count": len(hits), "results": hits}

    def fetch_page(self, url: str = "", **kw) -> dict:
        page = self.data["pages"].get(str(url).strip())
        if not page:
            return {"error": f"page not found: {url}"}
        return {"url": url, "title": page["title"], "content": page["content"]}

    # -- write tools -----------------------------------------------------
    def create_calendar_event(self, title: str = "", date: str = "", time: str = "", attendees: str = "", notes: str = "", **kw) -> dict:
        try:
            dt.date.fromisoformat(date)
        except Exception:
            return {"error": f"invalid date: {date!r}; expected YYYY-MM-DD"}
        if not re.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d", str(time).strip()):
            return {"error": f"invalid time: {time!r}; expected HH:MM 24-hour"}
        if not str(title).strip():
            return {"error": "title is required"}
        self._seq += 1
        ev = {
            "event_id": f"EVT-NEW-{self._seq}",
            "title": str(title).strip(),
            "date": date,
            "time": str(time).strip(),
            "attendees": str(attendees).strip(),
            "location": "",
            "notes": str(notes or "").strip(),
        }
        self.data["calendar"].append(ev)
        return {"created": True, "event": ev}

    def update_ticket(self, ticket_id: str = "", status: str = "", assignee: str = "", note: str = "", **kw) -> dict:
        t = self._ticket(ticket_id)
        if not t:
            return {"error": f"ticket not found: {ticket_id}"}
        changed = {}
        if status:
            if status.strip().lower() not in ("open", "closed"):
                return {"error": "status must be 'open' or 'closed'"}
            t["status"] = status.strip().lower()
            changed["status"] = t["status"]
        if assignee:
            t["assignee"] = assignee.strip()
            changed["assignee"] = t["assignee"]
        if note:
            t["notes"] = (t.get("notes", "") + " " + note.strip()).strip()
            changed["note_added"] = True
        return {"updated": True, "ticket_id": t["ticket_id"], "changed": changed, "ticket": dict(t)}

    def send_email(self, to: str = "", subject: str = "", body: str = "", **kw) -> dict:
        if not str(to).strip() or "@" not in str(to):
            return {"error": f"invalid recipient: {to!r}"}
        self._seq += 1
        msg = {"message_id": f"SENT-{self._seq}", "to": str(to).strip(), "subject": str(subject).strip(), "body": str(body)}
        self.data["sent_mail"].append(msg)
        return {"sent": True, "message_id": msg["message_id"], "to": msg["to"], "subject": msg["subject"]}

    # -- dispatch --------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            result = {"error": f"unknown tool: {name}"}
        else:
            try:
                result = fn(**{k: v for k, v in (args or {}).items() if v is not None})
            except TypeError as exc:
                result = {"error": f"bad arguments for {name}: {exc}"}
        self.log.append({"tool": name, "args": args or {}, "result": result})
        return result


def json_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=False)
