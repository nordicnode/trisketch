"""Large-scale synthetic-schema corpus for decision pretraining.

288 schemas = 12 archetypes x 24 domains. Each schema: one typed choice
question (+ derived noul) over a domain's objects. Option names and
descriptions have paraphrase variants sampled per instance; states are
keyword clauses from the gold option plus optional hard-negative
distractor clauses, rendered in varied formats (ticket/email/JSON/chat).
Held-out schemas ((a*7+d*3) % 5 == 0) go to a separate validation file and
are NEVER trained on — the honest unseen-schema zero-shot test.
Output rows mirror td_features format: {schema_id, workflow, state_obj,
questions_obj, gold_obj, flat}.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from td_features import flatten

# option: key, name variants, desc variants, keyword clauses ({obj} slot)
def O(key, names, descs, kws):
    return {"key": key, "names": names, "descs": descs, "kws": kws}

ARCHETYPES = [
  {"id": "support_triage", "instructions": ["Which team should handle this?", "Route this request to the right team.", "Who owns this issue?"],
   "options": [
     O("billing", ["billing", "payments", "accounts_payable"], ["invoices, payments and refunds", "charges and billing questions", "money and payment problems"], ["I was charged twice for the {obj}", "there is a duplicate charge on the {obj}", "the invoice for the {obj} looks wrong"]),
     O("technical", ["technical", "support", "engineering"], ["bugs, outages and system errors", "technical faults", "the system is not working"], ["the {obj} stopped working completely", "the {obj} crashes every time I open it", "I get an error message from the {obj}"]),
     O("account", ["account", "access", "login"], ["login and account access problems", "sign-in and password issues", "account settings"], ["I cannot log into the {obj}", "my password for the {obj} stopped working", "I am locked out of the {obj}"]),
     O("shipping", ["shipping", "delivery", "logistics"], ["delivery and shipping problems", "orders not arriving", "dispatch and tracking"], ["my order for the {obj} never arrived", "the {obj} was delivered to the wrong address", "tracking for the {obj} has not moved in days"]),
     O("other", ["other", "general", "misc"], ["everything else", "general questions", "anything not covered above"], ["I have a general question about the {obj}", "just wondering about the {obj}", "a general enquiry about opening hours"]),
   ]},
  {"id": "repair_intake", "instructions": ["What kind of work does this need?", "Classify this repair request.", "What is wrong here?"],
   "options": [
     O("hardware_fault", ["hardware", "device_fault", "broken_part"], ["a physical part is broken or faulty", "hardware damage", "the device itself is broken"], ["the {obj} has a cracked casing", "a button fell off the {obj}", "the {obj} makes a rattling noise"]),
     O("software_bug", ["software", "bug", "glitch"], ["a software bug or glitch", "the program behaves wrongly", "a fault in the software"], ["the {obj} freezes on the settings page", "the {obj} shows the wrong values", "the {obj} app closes without warning"]),
     O("installation", ["installation", "setup", "install"], ["installing or setting up equipment", "first-time setup needed", "installation work"], ["we need the {obj} installed at the new site", "please set up the {obj} for the team", "the {obj} was delivered and needs installing"]),
     O("maintenance", ["maintenance", "service", "upkeep"], ["routine maintenance or servicing", "scheduled servicing", "cleaning and upkeep"], ["the {obj} is due for its annual service", "the {obj} needs a clean and check", "routine maintenance is due on the {obj}"]),
     O("replacement", ["replacement", "replace", "new_unit"], ["the unit needs replacing entirely", "swap for a new one", "beyond economical repair"], ["the {obj} is beyond repair and must be replaced", "we need a replacement {obj}", "the {obj} died and we need a new one"]),
   ]},
  {"id": "access_control", "instructions": ["What access action is required?", "Classify this access request.", "What should happen to access?"],
   "options": [
     O("grant_access", ["grant", "give_access", "enable"], ["give a user access", "enable permissions", "approve access"], ["please give the new starter access to the {obj}", "she needs permission to use the {obj}", "enable access to the {obj} for the contractor"]),
     O("revoke_access", ["revoke", "remove_access", "disable"], ["remove a user's access", "disable permissions", "withdraw access"], ["he left the company, remove his access to the {obj}", "disable the {obj} account for the leaver", "revoke permission on the {obj} immediately"]),
     O("reset_credentials", ["reset", "password_reset", "credentials"], ["reset password or credentials", "user locked out, reset login", "forgotten credentials"], ["the user forgot their {obj} password", "reset the login for the {obj}", "credentials for the {obj} no longer work"]),
     O("audit_access", ["audit", "review_access", "check"], ["review who has access", "access audit", "check permissions"], ["audit who can access the {obj}", "review the permission list for the {obj}", "check whether access to the {obj} is appropriate"]),
   ]},
  {"id": "order_issue", "instructions": ["What went wrong with this order?", "Classify the order problem.", "What is the issue with the order?"],
   "options": [
     O("wrong_item", ["wrong_item", "wrong_order", "incorrect"], ["the wrong item was sent", "incorrect item delivered", "not what was ordered"], ["the wrong {obj} arrived in the box", "we ordered one {obj} and received another", "the delivered {obj} is the wrong model"]),
     O("damaged_item", ["damaged", "broken_item", "damaged_delivery"], ["the item arrived damaged", "broken on arrival", "damaged in transit"], ["the {obj} arrived with a dent", "the {obj} was smashed in transit", "packaging was crushed and the {obj} is cracked"]),
     O("missing_item", ["missing", "not_delivered", "lost"], ["an item is missing", "part of the order missing", "never arrived"], ["one {obj} from the order is missing", "the {obj} never turned up", "the parcel is short one {obj}"]),
     O("late_delivery", ["late", "delayed", "slow_delivery"], ["delivery is late", "order delayed", "arrived too late"], ["the {obj} arrived three days late", "delivery of the {obj} keeps slipping", "the {obj} is still in transit after a week"]),
   ]},
  {"id": "payment_issue", "instructions": ["What payment problem is this?", "Classify the payment issue.", "What happened with the payment?"],
   "options": [
     O("failed_payment", ["failed", "declined", "payment_failed"], ["the payment failed or was declined", "card declined", "payment did not go through"], ["the payment for the {obj} was declined", "my card was refused when paying for the {obj}", "the {obj} payment failed twice"]),
     O("duplicate_charge", ["duplicate", "charged_twice", "double_charge"], ["charged twice for the same thing", "duplicate payment taken", "money taken two times"], ["I was charged twice for the {obj}", "two payments left my account for one {obj}", "the {obj} appears twice on my statement"]),
     O("refund_request", ["refund", "money_back", "reimburse"], ["the customer wants money back", "a refund is requested", "reimbursement needed"], ["please refund the {obj}, it is unusable", "I would like my money back for the {obj}", "can we be reimbursed for the {obj}"]),
     O("invoice_question", ["invoice_query", "billing_question", "invoice"], ["a question about an invoice", "invoice does not match", "billing query"], ["the invoice for the {obj} has the wrong amount", "why was the {obj} billed at this rate", "the {obj} invoice lists a fee I do not recognise"]),
   ]},
  {"id": "scheduling", "instructions": ["What scheduling action is needed?", "Classify this scheduling request.", "What should be booked or changed?"],
   "options": [
     O("book", ["book", "schedule", "new_booking"], ["make a new booking", "schedule something new", "arrange a slot"], ["please book the {obj} for next Tuesday", "we need to schedule the {obj}", "arrange a time for the {obj}"]),
     O("reschedule", ["reschedule", "move", "rebook"], ["move an existing booking", "change the time", "rebook for later"], ["we need to move the {obj} appointment", "can the {obj} be rebooked for Friday", "the time for the {obj} does not work, please reschedule"]),
     O("cancel", ["cancel", "cancellation", "call_off"], ["cancel a booking", "withdraw the appointment", "call it off"], ["please cancel the {obj} booking", "we no longer need the {obj} slot, cancel it", "cancel the {obj} appointment entirely"]),
     O("remind", ["remind", "reminder", "notify"], ["send a reminder", "chase an appointment", "notify about timing"], ["please remind the owner about the {obj}", "send a reminder for the {obj}", "nobody confirmed the {obj}, chase it"]),
   ]},
  {"id": "content_review", "instructions": ["What should happen to this content?", "Classify the review decision.", "What is the review outcome?"],
   "options": [
     O("approve", ["approve", "accept", "publish"], ["content is fine, approve it", "accept and publish", "passes review"], ["the {obj} submission looks good to publish", "this {obj} draft meets the guidelines", "approve the {obj} as submitted"]),
     O("reject", ["reject", "remove", "deny"], ["content must be rejected", "remove it", "does not meet standards"], ["this {obj} content breaks the rules", "reject the {obj} submission", "the {obj} posting should be removed"]),
     O("escalate_human", ["escalate", "human_review", "manual_review"], ["pass to a human reviewer", "needs human judgement", "escalate for manual review"], ["a person should look at the {obj} before deciding", "the {obj} case is borderline, escalate it", "send the {obj} to a human reviewer"]),
     O("request_changes", ["changes", "revise", "feedback"], ["send back for changes", "needs edits before approval", "request revisions"], ["the {obj} needs edits before it can pass", "ask the author to revise the {obj}", "send the {obj} back with comments"]),
   ]},
  {"id": "severity", "instructions": ["How severe is this?", "Classify the severity.", "What severity level is this?"],
   "options": [
     O("sev1_critical", ["critical", "sev1", "highest"], ["critical, act immediately", "highest severity", "service down"], ["the {obj} is completely down and customers are affected", "everything using the {obj} has stopped", "a total outage of the {obj}"]),
     O("sev2_major", ["major", "sev2", "high"], ["major impact, urgent", "second-highest severity", "seriously degraded"], ["the {obj} is badly degraded for most users", "a major part of the {obj} is failing", "the {obj} works but badly for many people"]),
     O("sev3_minor", ["minor", "sev3", "medium"], ["minor issue, limited impact", "middle severity", "some users affected"], ["a few users report the {obj} is slow", "the {obj} has a minor fault affecting a small group", "the {obj} issue affects one team only"]),
     O("sev4_trivial", ["trivial", "sev4", "low"], ["trivial cosmetic issue", "lowest severity", "barely noticeable"], ["a typo on the {obj} label", "the {obj} has a cosmetic scratch", "a tiny cosmetic issue with the {obj}"]),
   ]},
  {"id": "feedback", "instructions": ["What kind of feedback is this?", "Classify the feedback.", "What is the sender saying?"],
   "options": [
     O("praise", ["praise", "positive", "compliment"], ["the sender is happy and praising", "positive feedback", "a compliment"], ["the {obj} service was wonderful, thank you", "everything about the {obj} was excellent", "huge thanks for the {obj} team"]),
     O("complaint", ["complaint", "negative", "unhappy"], ["the sender is unhappy", "a complaint", "negative feedback"], ["I am very unhappy with the {obj}", "the {obj} experience was terrible", "this complaint is about the {obj} service"]),
     O("question", ["question", "enquiry", "asking"], ["the sender is asking something", "a question is being asked", "they want information"], ["can you tell me more about the {obj}", "a quick question about the {obj}", "how does the {obj} work exactly"]),
     O("suggestion", ["suggestion", "idea", "recommendation"], ["the sender suggests an improvement", "an idea is being offered", "a recommendation"], ["you should improve the {obj} by adding dark mode", "my suggestion: upgrade the {obj}", "here is an idea for the {obj}"]),
   ]},
  {"id": "document_class", "instructions": ["What type of document is this?", "Classify this document.", "What kind of document is it?"],
   "options": [
     O("contract", ["contract", "agreement", "terms"], ["a contract or agreement", "signed terms", "legal agreement"], ["both parties signed the {obj}", "the {obj} sets out the terms of agreement", "this {obj} is the signed agreement"]),
     O("invoice", ["invoice", "bill", "receipt"], ["an invoice or bill", "a payment demand document", "a receipt"], ["this {obj} shows an amount due", "the {obj} lists charges to be paid", "payment is requested in the {obj}"]),
     O("report", ["report", "analysis", "findings"], ["a report with findings", "an analysis document", "a summary of results"], ["the {obj} summarizes the quarterly findings", "results are presented in the {obj}", "this {obj} analyses the data"]),
     O("correspondence", ["letter", "email", "correspondence"], ["a letter or email", "written correspondence", "a message document"], ["this {obj} is a letter to the team", "the {obj} was sent by email last week", "a short note in the {obj}"]),
   ]},
  {"id": "candidate_screen", "instructions": ["What is the screening outcome?", "Classify this candidate.", "What should happen next with this candidate?"],
   "options": [
     O("shortlist", ["shortlist", "advance", "proceed"], ["the candidate should be shortlisted", "move them forward", "strong candidate"], ["the candidate for the {obj} role looks strong", "this {obj} applicant meets every requirement", "shortlist this {obj} candidate"]),
     O("reject", ["reject", "decline", "turn_down"], ["the candidate is rejected", "not suitable, decline", "turn them down"], ["the {obj} applicant lacks the required experience", "this {obj} candidate is not a fit", "decline the {obj} application"]),
     O("interview", ["interview", "meet", "call"], ["invite to interview", "arrange a meeting", "next step is an interview"], ["invite the {obj} candidate for interview", "this {obj} applicant should meet the panel", "book a call with the {obj} candidate"]),
     O("hold", ["hold", "waitlist", "pending"], ["keep on hold", "waitlist the candidate", "decide later"], ["keep the {obj} candidate on hold for now", "the {obj} applicant is a maybe, waitlist them", "park this {obj} application pending budget"]),
   ]},
  {"id": "safety_check", "instructions": ["What is the safety outcome?", "Classify this safety check.", "Is this safe to proceed?"],
   "options": [
     O("safe", ["safe", "proceed", "ok_to_proceed"], ["it is safe to proceed", "no hazards found", "all clear"], ["the {obj} passed every safety check", "no hazards were found around the {obj}", "the {obj} area is safe to use"]),
     O("needs_fix", ["needs_fix", "fix_first", "remedy"], ["a hazard must be fixed first", "remedy required before proceeding", "fix the problem first"], ["a guardrail on the {obj} is loose and must be fixed", "the {obj} has a small hazard to remedy", "repair the {obj} before anyone proceeds"]),
     O("blocked", ["blocked", "do_not_proceed", "stop"], ["work must not proceed", "seriously dangerous, stop", "blocked for safety"], ["the {obj} is dangerous and work must stop", "a serious hazard makes the {obj} unsafe to approach", "do not proceed near the {obj}, it is blocked"]),
   ]},
]

DOMAINS = {
  "it_helpdesk": ["laptop", "VPN gateway", "mailbox", "printer", "server", "wifi network", "badge reader", "phone system"],
  "clinic": ["appointment system", "medical records", "lab queue", "pharmacy stock", "imaging scanner", "patient portal", "vaccination list", "referral queue"],
  "garage": ["brake system", "scheduling board", "parts inventory", "diagnostic scanner", "ramp lifts", "courtesy car fleet", "invoice ledger", "booking diary"],
  "library": ["catalogue", "loan desk", "reading room", "archive stacks", "ebook licences", "returns trolley", "member database", "children's section"],
  "bakery": ["oven rota", "flour store", "wedding cake order book", "till system", "delivery van", "allergen matrix", "morning bake list", "wholesale accounts"],
  "aquarium": ["reef tank", "koi pond", "filtration plant", "feeding rota", "ticket desk", "quarantine tank", "water lab", "gift shop till"],
  "bike_share": ["docking station", "fleet bikes", "unlock app", "rebalancing van", "repair depot", "member accounts", "station map", "theft reports"],
  "hotel": ["reservation system", "room keys", "housekeeping rota", "minibar stock", "wake-up call list", "concierge desk", "laundry service", "room service menu"],
  "school": ["enrolment records", "timetable", "lab computers", "bus routes", "exam papers", "canteen orders", "library loans", "trip consent forms"],
  "ecommerce": ["checkout", "warehouse scanner", "delivery van", "returns portal", "stock ledger", "customer accounts", "promo codes", "chat support"],
  "banking": ["current accounts", "card payments", "loan book", "fraud queue", "branch appointments", "statement archive", "savings products", "safe deposit"],
  "estate_agent": ["viewing diary", "property listings", "tenancy agreements", "key safe", "repair contractors", "offers log", "deposit records", "move-in packs"],
  "gym": ["membership system", "class timetable", "treadmills", "locker keys", "PT bookings", "sauna rota", "cafe till", "lost property"],
  "farm": ["irrigation controller", "livestock records", "milking parlour", "feed store", "harvest rota", "cold store", "fence lines", "market stall orders"],
  "museum": ["ticket desk", "gallery rota", "loans out", "archive photos", "cafe till", "guided tour bookings", "conservation lab", "shop stock"],
  "courier": ["handheld scanners", "depot rota", "van fleet", "parcel cages", "tracking system", "customer notifications", "fuel cards", "return labels"],
  "plumbing": ["job board", "van stock", "boiler parts", "callout rota", "invoice book", "customer records", "pressure test kit", "emergency phone"],
  "dentist": ["appointment book", "hygiene rota", "x-ray unit", "steriliser", "patient records", "lab orders", "insurance claims", "waiting list"],
  "university": ["course catalogue", "exam timetable", "library loans", "lab booking", "research grants", "student records", "lecture capture", "accommodation offers"],
  "airline_ops": ["flight schedule", "crew roster", "baggage system", "gate assignments", "ticket refunds", "maintenance log", "weather feeds", "stand allocation"],
  "charity": ["donation records", "volunteer rota", "food bank stock", "grant applications", "beneficiary files", "fundraising events", "shop tills", "van deliveries"],
  "construction": ["site diary", "material deliveries", "tool store", "permit desk", "inspector visits", "snagging list", "hire fleet", "subcontractor invoices"],
  "veterinary": ["appointment book", "kennel rota", "drug cupboard", "lab samples", "surgery schedule", "pet records", "food stock", "referral letters"],
  "print_shop": ["press schedule", "paper store", "proofing desk", "delivery rota", "invoice ledger", "design files", "binding bench", "customer portal"],
}

FORMATS = [
    lambda body: body,
    lambda body: f"Subject: request\n\n{body}",
    lambda body: f"Hi team,\n{body}\nThanks!",
    lambda body: "customer: " + body,
    lambda body: json.dumps({"message": body}),
]

DISTRACTOR_TEMPLATES = [
    "(note: {other} was already checked and is fine)",
    "This is not about {other} — that was resolved last week.",
    "Ignore the earlier {other} issue; that is closed.",
    "Separately, {other} is working normally.",
]

def make_instance(rng, arch, domain, objects, schema_id):
    opts = arch["options"]
    gold_i = int(rng.integers(0, len(opts)))
    gold = opts[gold_i]
    kw = rng.choice(gold["kws"])
    obj = rng.choice(objects)
    clause = kw.format(obj=obj)
    body = clause[0].upper() + clause[1:] + "."
    if rng.random() < 0.45:
        others = [o for j, o in enumerate(opts) if j != gold_i]
        other = others[int(rng.integers(0, len(others)))]
        okw = rng.choice(other["kws"]).format(obj=rng.choice(objects))
        body += " " + rng.choice(DISTRACTOR_TEMPLATES).format(other=okw)
    if rng.random() < 0.3:
        body += " " + rng.choice([
            "This is urgent.", "It happened again this morning.",
            "Please reply today.", "Second time this week.", "Photos attached.",
            "The customer is waiting.", "",
        ])
    text = rng.choice(FORMATS)(body.strip())
    # paraphrased presentation per instance
    presented = []
    for o in opts:
        presented.append((rng.choice(o["names"]), rng.choice(o["descs"])))
    instr = rng.choice(arch["instructions"])
    gold_name = presented[gold_i][0]
    probs = {n: (0.85 if n == gold_name else 0.15 / max(1, len(opts) - 1)) for n, _ in presented}
    questions = {"intent": {"type": "choice", "instructions": instr,
                            "criteria": {n: d for n, d in presented}}}
    gold_obj = {"intent": {"type": "choice", "label": gold_name,
                           "probabilities": probs, "confidence": 0.85}}
    return {"schema_id": schema_id, "workflow": schema_id,
            "state_obj": {"text": text}, "flat": text,
            "questions_obj": questions, "gold_obj": gold_obj}

def make_noul(rng, arch, domain, objects, schema_id):
    opts = arch["options"]
    gold_i = int(rng.integers(0, len(opts)))
    gold = opts[gold_i]
    kw = rng.choice(gold["kws"]).format(obj=rng.choice(objects))
    body = kw[0].upper() + kw[1:] + "."
    text = rng.choice(FORMATS)(body)
    if rng.random() < 0.5:
        target_name = rng.choice(gold["names"]); truth = True
    else:
        others = [o for j, o in enumerate(opts) if j != gold_i]
        target_name = rng.choice(rng.choice(others)["names"]); truth = False
    instr = f"Is this primarily about {target_name}?"
    p = 0.85 if truth else 0.15
    questions = {"intent": {"type": "noul", "instructions": instr,
                            "criteria": {"true": f"Yes, this is about {target_name}.",
                                         "false": f"No, this is about something else."}}}
    gold_obj = {"intent": {"type": "noul", "label": "true" if truth else "false",
                           "noul": p, "probabilities": {"true": p, "false": 1 - p},
                           "confidence": max(p, 1 - p)}}
    return {"schema_id": schema_id, "workflow": schema_id,
            "state_obj": {"text": text}, "flat": text,
            "questions_obj": questions, "gold_obj": gold_obj}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-schema", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-train", default="data/synth_schemas_train.jsonl")
    ap.add_argument("--out-val", default="data/synth_schemas_val.jsonl")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    domain_names = sorted(DOMAINS.keys())
    train_rows, val_rows = [], []
    n_schemas = 0
    for ai, arch in enumerate(ARCHETYPES):
        for di, dname in enumerate(domain_names):
            schema_id = f"{arch['id']}::{dname}"
            held_out = ((ai * 7 + di * 3) % 5 == 0)
            rows = []
            for _ in range(args.per_schema):
                rows.append(make_instance(rng, arch, dname, DOMAINS[dname], schema_id))
            for _ in range(args.per_schema // 3):
                rows.append(make_noul(rng, arch, dname, DOMAINS[dname], schema_id))
            (val_rows if held_out else train_rows).extend(rows)
            n_schemas += 1
    rng.shuffle(train_rows); rng.shuffle(val_rows)
    for path, rows in [(args.out_train, train_rows), (args.out_val, val_rows)]:
        out = ROOT / path
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{path}: {len(rows)} rows")
    print(f"schemas total={n_schemas} train_rows={len(train_rows)} val_rows={len(val_rows)}")

if __name__ == "__main__":
    main()

