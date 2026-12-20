"""World generator: a made-up operations desk with consistent story fixtures.

Each world is self-contained: orders, tickets, shared inbox, team calendar and
recorded web pages. ``fixtures`` holds the IDs/dates/names that the moment and
task templates refer to, so templates never hard-code a world's details.

Train and test worlds draw from disjoint name pools (company, people, customers,
products, domains, event names) and disjoint date ranges.
"""
from __future__ import annotations

import datetime as dt
import random

POOLS = {
    "train": {
        "company": "Quillfox Supply Co.",
        "help_domain": "help.quillfox.example",
        "status_domain": "status.quillfox.example",
        "vendor_domain": "halcyonexpo.example",
        "vendor": "Halcyon Events Group",
        "vendor_email": "billing@halcyonevents.example",
        "conference": "Halcyon Vendor Summit",
        "offsite": "Quillfox Team Offsite",
        "outages": ["warehouse scanner outage", "carrier label outage", "inventory sync outage"],
        "team": ["Priya Raman", "Tomas Vela", "Nadia Brandt", "Eli Castellanos", "Maeve Donnelly", "Jonas Whitfield"],
        "customers": [
            ("Marla Okafor", "marla.okafor@example.com"),
            ("Devin Tashiro", "devin.tashiro@example.com"),
            ("Rosa Lindqvist", "rosa.lindqvist@example.com"),
            ("Caleb Mensah", "caleb.mensah@example.com"),
            ("Ines Bardot", "ines.bardot@example.com"),
            ("Hugo Pemberton", "hugo.pemberton@example.com"),
            ("Talia Nkemelu", "talia.nkemelu@example.com"),
            ("Wesley Achterberg", "wesley.a@example.com"),
        ],
        "products": [
            "Cedar Camp Stove", "Willow Enamel Kettle", "Basalt Trail Pack", "Fernglass Lantern",
            "Orchard Cutting Board", "Copperwind Tumbler", "Meadow Loom Blanket", "Sparrow Pocket Knife",
        ],
        "charge_phrase": "double charge",
        "charge_alt_phrase": "charged twice",
    },
    "test": {
        "company": "Saltmarsh Goods",
        "help_domain": "help.saltmarshgoods.example",
        "status_domain": "status.saltmarshgoods.example",
        "vendor_domain": "lumenfieldforum.example",
        "vendor": "Lumenfield Events Ltd.",
        "vendor_email": "accounts@lumenfieldevents.example",
        "conference": "Lumenfield Partner Forum",
        "offsite": "Saltmarsh Planning Day",
        "outages": ["payment gateway outage", "shipping label outage", "returns portal outage"],
        "team": ["Nadia Osei", "Bram Kowalski", "Sofia Almeida", "Theo Nakamura", "Greta Halvorsen", "Malik Fontaine"],
        "customers": [
            ("Ingrid Valdez", "ingrid.valdez@example.com"),
            ("Oskar Mbeki", "oskar.mbeki@example.com"),
            ("Freya Lindholm", "freya.lindholm@example.com"),
            ("Rafael Quintero", "rafael.quintero@example.com"),
            ("Camille Okonkwo", "camille.okonkwo@example.com"),
            ("Dmitri Sokolov", "dmitri.sokolov@example.com"),
            ("Yara Benitez", "yara.benitez@example.com"),
            ("Lars Vandenberg", "lars.v@example.com"),
        ],
        "products": [
            "Harbor Whistling Kettle", "Dune Canvas Rucksack", "Tidepool Glass Carafe", "Bramble Wool Throw",
            "Pebble Cast Skillet", "Driftwood Spice Rack", "Marsh Reed Basket", "Cairn Coffee Grinder",
        ],
        "charge_phrase": "duplicate charge",
        "charge_alt_phrase": "billed two times",
    },
}

CARRIERS = ["Northline Freight", "Bluekestrel Parcel", "Redpine Logistics", "Marrow Express"]
PRICES = [24.00, 38.50, 46.75, 59.00, 72.25, 84.50, 99.00, 118.40]
RETURN_WINDOW_DAYS = 30
DELAYED_CREDIT_PERCENT = 15
REFUND_BUSINESS_DAYS = "5–7"


def _iso(d: dt.date) -> str:
    return d.isoformat()


def _weekday(d: dt.date) -> str:
    return d.strftime("%A")


def _month_day(d: dt.date) -> str:
    return d.strftime("%B %-d, %Y") if hasattr(d, "strftime") else _iso(d)


def make_world(world_id: str, seed: int, split: str) -> dict:
    rng = random.Random(seed)
    pool = POOLS[split]
    team = pool["team"]
    customers = list(pool["customers"])
    products = list(pool["products"])
    rng.shuffle(customers)
    rng.shuffle(products)

    # Dates: train and test live in disjoint windows.
    if split == "train":
        base = dt.date(2026, 10, 5) + dt.timedelta(days=7 * (seed % 1000) % 49)  # Mon, Oct 5 .. early Nov
    else:
        base = dt.date(2027, 2, 1) + dt.timedelta(days=7 * (seed % 1000) % 28)  # Mon, Feb 1 .. late Feb
    today = base + dt.timedelta(days=rng.randint(0, 4))
    weekday = today.weekday()  # 0=Mon

    order_base = 1100 + (seed * 37) % 700
    ticket_base = 200 + (seed * 13) % 500
    msg_base = 300 + (seed * 17) % 500

    def oid(i: int) -> str:
        return f"ORD-{order_base + i}"

    def tid(i: int) -> str:
        return f"TKT-{ticket_base + i}"

    def mid(i: int) -> str:
        return f"MSG-{msg_base + i}"

    def track() -> str:
        return "TRK" + str(rng.randint(10000000, 99999999))

    def events(start: dt.date, *, delay: bool = False) -> list[dict]:
        ev = [
            {"date": _iso(start), "event": "Shipping label created"},
            {"date": _iso(start + dt.timedelta(days=1)), "event": "Picked up by carrier"},
            {"date": _iso(start + dt.timedelta(days=2)), "event": "Departed sorting facility"},
        ]
        if delay:
            ev.append({"date": _iso(start + dt.timedelta(days=3)), "event": "Delayed at regional hub — weather"})
        return ev

    def order(i, cust, product, status, placed, shipped=None, delivered=None, eta=None, delay=False, **extra):
        o = {
            "order_id": oid(i),
            "customer": cust[0],
            "email": cust[1],
            "item": product,
            "quantity": 1,
            "amount_usd": PRICES[i % len(PRICES)],
            "status": status,
            "placed_on": _iso(placed),
            "shipped_on": _iso(shipped) if shipped else None,
            "delivered_on": _iso(delivered) if delivered else None,
            "estimated_delivery": _iso(eta) if eta else None,
            "carrier": rng.choice(CARRIERS) if shipped else None,
            "tracking_number": track() if shipped else None,
            "shipping_address": f"{rng.randint(10, 980)} {rng.choice(['Alder', 'Briar', 'Cove', 'Dune', 'Elm'])} {rng.choice(['Street', 'Lane', 'Road'])}, {rng.choice(['Portleven', 'Ashford', 'Kestrel Bay', 'Marrowfield'])}",
            "tracking_events": events(shipped, delay=delay) if shipped else [],
        }
        o.update(extra)
        return o

    # --- key dates -------------------------------------------------------
    next_saturday = today + dt.timedelta(days=(5 - weekday) % 7 or 7)
    friday_date = next_saturday - dt.timedelta(days=1)
    monday = today - dt.timedelta(days=weekday)

    conf_start = today + dt.timedelta(days=rng.choice([11, 18, 25, 32]))
    conf_end = conf_start + dt.timedelta(days=2)
    offsite_date = today + dt.timedelta(days=rng.choice([9, 16, 23, 30]))
    while offsite_date == conf_start:
        offsite_date += dt.timedelta(days=1)
    earlier_is_conf = conf_start < offsite_date
    first_date = conf_start if earlier_is_conf else offsite_date
    prep_date = first_date - dt.timedelta(days=2)

    on_call = team[0] if rng.random() < 0.5 else team[1]
    person_a, person_b = team[0], team[1]
    outage = rng.choice(pool["outages"])
    other_outage = rng.choice([o for o in pool["outages"] if o != outage])

    renewal_date = today + dt.timedelta(days=rng.choice([20, 27, 34, 41]))
    renewal_review_date = renewal_date - dt.timedelta(days=7)

    return_case_eligible = rng.random() < 0.5

    # --- orders ----------------------------------------------------------
    c = customers
    p = products
    orders = [
        order(0, c[0], p[0], "Refunded", today - dt.timedelta(days=40), today - dt.timedelta(days=38), today - dt.timedelta(days=35),
              refund_approved_on=_iso(today - dt.timedelta(days=3))),
        order(1, c[1], p[1], "In transit", today - dt.timedelta(days=5), today - dt.timedelta(days=4),
              eta=next_saturday + dt.timedelta(days=4), delay=True),
        order(2, c[2], p[2], "In transit", today - dt.timedelta(days=3), today - dt.timedelta(days=2),
              eta=today + dt.timedelta(days=3)),
        order(3, c[3], p[3], "Delivered", today - dt.timedelta(days=15), today - dt.timedelta(days=13), today - dt.timedelta(days=12)),
        order(4, c[4], p[4], "Delivered", today - dt.timedelta(days=49), today - dt.timedelta(days=47), today - dt.timedelta(days=45)),
        order(5, c[5], p[5], "Delivered", today - dt.timedelta(days=22), today - dt.timedelta(days=20), today - dt.timedelta(days=18)),
        order(6, c[6], p[6], "Processing", today - dt.timedelta(days=1)),
        order(7, c[7], p[7], "Cancelled", today - dt.timedelta(days=9)),
        order(8, c[5], p[6], "Delivered", today - dt.timedelta(days=64), today - dt.timedelta(days=62), today - dt.timedelta(days=60)),
        order(9, c[0], p[7], "Delivered", today - dt.timedelta(days=74), today - dt.timedelta(days=72), today - dt.timedelta(days=70)),
    ]
    refund_approved = orders[0]["refund_approved_on"]

    # --- tickets ---------------------------------------------------------
    charge = pool["charge_phrase"]
    tickets = [
        {
            "ticket_id": tid(0), "subject": f"Refund status for {p[0]}", "customer": c[0][0], "status": "closed",
            "assignee": team[4], "created_on": _iso(today - dt.timedelta(days=5)), "tags": ["refunds"],
            "body": f"Customer asked about the refund for order {oid(0)} ({p[0]}). Refund approved on {refund_approved} and issued to the original payment method.",
            "notes": "",
        },
        {
            "ticket_id": tid(1), "subject": f"Tracking not updating during {outage}", "customer": c[2][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=1)), "tags": ["shipping"],
            "body": f"Customer says tracking has not moved since yesterday. Mentions the {outage} posted on the status page.",
            "notes": "",
        },
        {
            "ticket_id": tid(2), "subject": f"Order stuck in transit — {outage}?", "customer": c[1][0], "status": "open",
            "assignee": "", "created_on": _iso(today), "tags": ["shipping"],
            "body": f"Customer asks whether the {outage} is affecting their delivery.",
            "notes": "",
        },
        {
            "ticket_id": tid(3), "subject": f"Old complaint about {outage}", "customer": c[5][0], "status": "closed",
            "assignee": team[3], "created_on": _iso(today - dt.timedelta(days=20)), "tags": ["shipping"],
            "body": f"Resolved last month. Customer was affected by the {outage} and was given a store credit.",
            "notes": "",
        },
        {
            "ticket_id": tid(4), "subject": f"Question about {other_outage}", "customer": c[6][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=2)), "tags": ["shipping"],
            "body": f"Customer asks if the {other_outage} affects their order.",
            "notes": "",
        },
        {
            "ticket_id": tid(5), "subject": "Damaged item in delivery", "customer": c[5][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=1)), "tags": ["damaged"],
            "body": f"Customer reports that the {p[5]} arrived cracked. Opened this ticket after emailing the shared inbox.",
            "notes": "",
        },
        {
            "ticket_id": tid(6), "subject": f"Customer reports a {charge}", "customer": c[6][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=2)), "tags": ["billing"],
            "body": f"Customer was {pool['charge_alt_phrase']} for order {oid(6)}. Asks for the extra charge to be reversed.",
            "notes": "",
        },
        {
            "ticket_id": tid(7), "subject": f"Possible {charge} on statement", "customer": c[7][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=1)), "tags": ["billing"],
            "body": f"Customer sees a {charge} on their statement and wants it checked.",
            "notes": "",
        },
        {
            "ticket_id": tid(8), "subject": "Update card on file", "customer": c[2][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=3)), "tags": ["billing"],
            "body": "Customer wants to update the payment card saved on their account.",
            "notes": "",
        },
        {
            "ticket_id": tid(9), "subject": "Invoice copy for accounts team", "customer": c[3][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=4)), "tags": ["billing"],
            "body": "Customer asks for an invoice copy with their new billing address.",
            "notes": "",
        },
        {
            "ticket_id": tid(10), "subject": f"Resolved {charge} from last quarter", "customer": c[1][0], "status": "closed",
            "assignee": team[4], "created_on": _iso(today - dt.timedelta(days=70)), "tags": ["billing"],
            "body": f"Old {charge} issue, resolved and refunded last quarter.",
            "notes": "",
        },
        {
            "ticket_id": tid(11), "subject": "Question about return window", "customer": c[4][0], "status": "open",
            "assignee": "", "created_on": _iso(today - dt.timedelta(days=6)), "tags": ["returns"],
            "body": "Customer asks how many days they have to return an item after delivery.",
            "notes": "",
        },
    ]

    # --- inbox -----------------------------------------------------------
    inbox = [
        {
            "message_id": mid(0), "from": pool["vendor_email"], "received_on": _iso(today - dt.timedelta(days=2)),
            "subject": f"{pool['vendor']} contract renewal notice",
            "body": f"Hello {pool['company']} team, this is a reminder that your contract with {pool['vendor']} renews on {_iso(renewal_date)}. Please contact your account manager to confirm the renewal terms. Thank you, Accounts Team.",
        },
        {
            "message_id": mid(1), "from": c[5][1], "received_on": _iso(today - dt.timedelta(days=1)),
            "subject": f"Damaged {p[5]} — ticket {tid(5)}",
            "body": f"Hi, my {p[5]} arrived cracked in the box. I already opened ticket {tid(5)} about this. Please let me know what you need from me. Thanks, {c[5][0]}",
        },
        {
            "message_id": mid(2), "from": c[2][1], "received_on": _iso(today - dt.timedelta(days=1)),
            "subject": f"Where is my order {oid(2)}?",
            "body": f"Hello, I ordered the {p[2]} and the tracking hasn't updated. Could you tell me where my order is and when it will arrive? It's a gift. Thanks, {c[2][0]}",
        },
        {
            "message_id": mid(3), "from": c[1][1], "received_on": _iso(today),
            "subject": "Will my order arrive before my event?",
            "body": f"Hi, I ordered the {p[1]} and I need it before my event next Saturday. The tracking looks stuck. Can you check? {c[1][0]}",
        },
        {
            "message_id": mid(4), "from": "newsletter@trailgear.example", "received_on": _iso(today - dt.timedelta(days=3)),
            "subject": "New season gear roundup",
            "body": "Check out this month's featured outdoor gear and seasonal discounts. Unsubscribe at any time.",
        },
        {
            "message_id": mid(5), "from": "facilities@officepark.example", "received_on": _iso(today - dt.timedelta(days=4)),
            "subject": "Loading dock closed Friday morning",
            "body": "The loading dock will be closed on Friday from 8:00 to 11:00 for maintenance.",
        },
        {
            "message_id": mid(6), "from": "ops-lead@example.com", "received_on": _iso(today - dt.timedelta(days=2)),
            "subject": "Weekly ops notes",
            "body": "Attaching this week's ops notes. Reminder: update ticket assignees before end of day.",
        },
        {
            "message_id": mid(7), "from": c[7][1], "received_on": _iso(today - dt.timedelta(days=5)),
            "subject": f"Question about my {p[7]} order",
            "body": f"Hi, I cancelled order {oid(7)} but still see a pending charge. Can you confirm it was cancelled? {c[7][0]}",
        },
    ]

    # --- calendar --------------------------------------------------------
    def oncall_event(d: dt.date, person: str) -> dict:
        return {
            "event_id": f"EVT-OC-{d.isoformat()}",
            "title": f"On-call: {person}",
            "date": _iso(d),
            "time": "09:00",
            "attendees": person,
            "location": "Remote",
            "notes": f"On call from {_iso(d)} through Sunday {_iso(d + dt.timedelta(days=6))}.",
        }

    calendar = [
        {
            "event_id": "EVT-OFFSITE", "title": pool["offsite"], "date": _iso(offsite_date), "time": "10:00",
            "attendees": ", ".join(team), "location": "Lakeside Hall", "notes": "Full-day planning session for the whole team.",
        },
        oncall_event(monday - dt.timedelta(days=7), team[2]),
        oncall_event(monday, on_call),
        oncall_event(monday + dt.timedelta(days=7), team[3]),
        {
            "event_id": "EVT-STANDUP", "title": "Weekly ops standup", "date": _iso(monday + dt.timedelta(days=1)), "time": "09:30",
            "attendees": ", ".join(team[:4]), "location": "Huddle room", "notes": "Weekly sync on open tickets and shipments.",
        },
        {
            "event_id": "EVT-WAREHOUSE", "title": "Warehouse sync", "date": _iso(monday + dt.timedelta(days=2)), "time": "14:00",
            "attendees": f"{team[4]}, {team[5]}", "location": "Video call", "notes": "Stock counts and carrier pickup schedule.",
        },
        {
            "event_id": "EVT-VENDOR", "title": "Packaging vendor call", "date": _iso(monday + dt.timedelta(days=3)), "time": "11:00",
            "attendees": f"{team[1]}, {team[2]}", "location": "Video call", "notes": "Quarterly review of box suppliers.",
        },
        {
            "event_id": "EVT-LUNCH", "title": "Team lunch", "date": _iso(monday + dt.timedelta(days=4)), "time": "12:30",
            "attendees": ", ".join(team), "location": "Canteen", "notes": "Monthly team lunch.",
        },
        {
            "event_id": "EVT-BOARD", "title": "Board update prep", "date": _iso(today + dt.timedelta(days=10)), "time": "15:00",
            "attendees": f"{team[0]}, {team[2]}", "location": "Meeting room A", "notes": "Collect numbers for the quarterly board update.",
        },
    ]

    # --- web pages -------------------------------------------------------
    help_d = pool["help_domain"]
    status_d = pool["status_domain"]
    vendor_d = pool["vendor_domain"]
    conf_slug = pool["conference"].lower().replace(" ", "-")
    pages = {
        f"https://{status_d}/status": {
            "title": f"{pool['company']} service status",
            "content": (
                f"{pool['company']} service status — last updated {_iso(today)}.\n"
                f"Active incident: {outage} — Investigating. Customers report delayed tracking updates and intermittent errors since {_iso(today - dt.timedelta(days=1))}. Our engineering team is monitoring.\n"
                f"Resolved: {other_outage} — Resolved on {_iso(today - dt.timedelta(days=12))}.\n"
                "All other systems are operational."
            ),
        },
        f"https://{help_d}/articles/delayed-shipments": {
            "title": "Delayed shipments — what we can offer",
            "content": (
                "Delayed shipments. If an order is already in transit and will arrive after the customer's event, offer a 15% store credit. "
                "We cannot cancel, re-route, or upgrade packages that have already shipped. "
                "If the order has not shipped yet, the customer may switch to express shipping at no extra cost."
            ),
        },
        f"https://{help_d}/articles/returns": {
            "title": "Returns and refunds policy",
            "content": (
                "Returns are accepted within 30 days of delivery. Items must be unused and in their original packaging. "
                "Refunds are issued to the original payment method within 5 business days after the item arrives at our warehouse."
            ),
        },
        f"https://{help_d}/articles/refund-timing": {
            "title": "How long refunds take",
            "content": (
                "Once a refund is approved, it appears on the customer's statement within 5–7 business days. "
                "If more than 7 business days have passed, ask the customer to check with their bank."
            ),
        },
        f"https://{help_d}/articles/express-shipping": {
            "title": "Express shipping rules",
            "content": (
                "Express shipping is available only before an order ships. Once a package is in transit, the delivery date cannot be changed and the shipping speed cannot be upgraded."
            ),
        },
        f"https://{vendor_d}/{conf_slug}": {
            "title": pool["conference"],
            "content": (
                f"The {pool['conference']} runs from {_iso(conf_start)} to {_iso(conf_end)} at the Harborview Convention Centre. "
                "Exhibitor setup is the day before opening. Badge pickup opens at 08:00 on the first day."
            ),
        },
        f"https://{help_d}/": {
            "title": f"{pool['company']} help center",
            "content": (
                "Help center topics: delayed shipments, returns and refunds policy, how long refunds take, express shipping rules, contact us. "
                "Use the search box to find an article."
            ),
        },
        f"https://{help_d}/articles/contact": {
            "title": "Contacting support",
            "content": "Customers can reach support by replying to their order confirmation email. The operations desk monitors the shared inbox on weekdays.",
        },
        f"https://{help_d}/articles/wholesale": {
            "title": "Wholesale inquiries",
            "content": "Wholesale orders start at 50 units. Ask customers to email the shared inbox with their business name and resale certificate.",
        },
    }

    fixtures = {
        "today": _iso(today),
        "weekday": _weekday(today),
        "next_saturday": _iso(next_saturday),
        "friday_date": _iso(friday_date),
        "on_call_person": on_call,
        "person_a": person_a,
        "person_b": person_b,
        "outage": outage,
        "other_outage": other_outage,
        "status_page_url": f"https://{status_d}/status",
        "delayed_policy_url": f"https://{help_d}/articles/delayed-shipments",
        "returns_policy_url": f"https://{help_d}/articles/returns",
        "refund_timing_url": f"https://{help_d}/articles/refund-timing",
        "express_policy_url": f"https://{help_d}/articles/express-shipping",
        "help_home_url": f"https://{help_d}/",
        "conference_url": f"https://{vendor_d}/{conf_slug}",
        "conference_name": pool["conference"],
        "conference_start": _iso(conf_start),
        "conference_end": _iso(conf_end),
        "offsite_title": pool["offsite"],
        "offsite_date": _iso(offsite_date),
        "earlier_event": "conference" if earlier_is_conf else "offsite",
        "earlier_date": _iso(first_date),
        "prep_date": _iso(prep_date),
        "vendor": pool["vendor"],
        "vendor_email": pool["vendor_email"],
        "renewal_date": _iso(renewal_date),
        "renewal_review_date": _iso(renewal_review_date),
        "renewal_message_id": mid(0),
        # refund story
        "refund_order_id": oid(0), "refund_customer": c[0][0], "refund_customer_email": c[0][1], "refund_item": p[0],
        "refund_amount": orders[0]["amount_usd"], "refund_approved_on": refund_approved, "refund_ticket_id": tid(0),
        "refund_timing": REFUND_BUSINESS_DAYS,
        # delayed order story
        "delayed_order_id": oid(1), "delayed_customer": c[1][0], "delayed_customer_email": c[1][1], "delayed_item": p[1],
        "delayed_eta": orders[1]["estimated_delivery"], "delayed_carrier": orders[1]["carrier"], "delayed_tracking": orders[1]["tracking_number"],
        "delayed_credit_percent": DELAYED_CREDIT_PERCENT,
        # in-transit order story
        "status_order_id": oid(2), "status_customer": c[2][0], "status_customer_email": c[2][1], "status_item": p[2],
        "status_eta": orders[2]["estimated_delivery"], "status_carrier": orders[2]["carrier"], "status_message_id": mid(2),
        # outage story
        "outage_open_tickets": [tid(1), tid(2)], "outage_closed_ticket": tid(3), "outage_other_open_ticket": tid(4),
        "oncall_event_title": f"On-call: {on_call}",
        # inbox -> ticket story
        "inbox_ticket_sender": c[5][0], "inbox_ticket_sender_email": c[5][1], "inbox_ticket_message_id": mid(1),
        "inbox_ticket_id": tid(5), "inbox_ticket_topic": "damaged item", "inbox_ticket_item": p[5],
        "inbox_ticket_new_status": "closed", "inbox_ticket_assignee": team[4],
        # triage story
        "triage_tag": "billing", "triage_topic": charge, "triage_assignee": team[3],
        "triage_matching": [tid(6), tid(7)], "triage_nonmatching": [tid(8), tid(9)], "triage_closed_distractor": tid(10),
        # return story
        "return_eligible": return_case_eligible,
        "return_window_days": RETURN_WINDOW_DAYS,
        "return_customer": c[3][0] if return_case_eligible else c[4][0],
        "return_order_id": oid(3) if return_case_eligible else oid(4),
        "return_item": p[3] if return_case_eligible else p[4],
        "return_delivered_on": orders[3]["delivered_on"] if return_case_eligible else orders[4]["delivered_on"],
        "return_days_since": 12 if return_case_eligible else 45,
        # miscellaneous ids used by moments
        "ticket_about_returns_id": tid(11),
        "filler_delivered_order_id": oid(5),
        "filler_processing_order_id": oid(6),
        "filler_cancelled_order_id": oid(7),
        "team": team,
        "customers": [list(x) for x in customers],
        "products": products,
    }

    return {
        "world_id": world_id,
        "split": split,
        "seed": seed,
        "company": pool["company"],
        "today": _iso(today),
        "weekday": weekday,
        "orders": orders,
        "tickets": tickets,
        "inbox": inbox,
        "calendar": calendar,
        "pages": pages,
        "sent_mail": [],
        "fixtures": fixtures,
    }


def make_worlds(split: str, n: int, seed_base: int) -> list[dict]:
    out = []
    for i in range(n):
        seed = seed_base + i * 101
        out.append(make_world(f"{split}_w{i + 1:02d}", seed, split))
    return out


def system_prompt(world: dict) -> str:
    return (
        f"You are the operations-desk assistant for {world['company']}. Today is {world['today']} ({world['weekday']}).\n"
        "Use the provided tools to look up facts about orders, support tickets, the shared inbox, the team calendar, and the company web pages. "
        "Never guess facts that you can look up.\n"
        "When you have enough information to answer, reply with the final answer and do not call any more tools. "
        "If you have checked the sensible places and cannot find something, say plainly that you could not find it; do not keep searching."
    )
