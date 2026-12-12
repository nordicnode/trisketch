"""Build sealed-v1 benchmark slices + manifest (hash-frozen).

Slices:
- clinc_test: CLINC150 official test (4,500). SELECTION-SEALED from now on:
  attempt#1 was residual_h3 research eval (recorded); future promotions budget 6.
- banking77_test: official test (3,080). REPORTING ONLY (used for model
  reporting throughout development; not a selection-sealed slice).
- news20_test: 20newsgroups test (7,532). REPORTING ONLY.
- fictional: synthetic-authored slice (below), templates disjoint from all
  training corpora. SELECTION-SEALED alongside CLINC.

Contamination check: fraction of sealed docs sharing any word 8-gram with
the Banking77 pack-train corpus texts.
"""
import hashlib, json, random
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/sealed"; OUT.mkdir(parents=True, exist_ok=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    return {"path": str(path.relative_to(ROOT)), "n": len(rows), "sha256": sha(path)}

# CLINC
clinc = json.load(open("/tmp/opencode/clinc_data_full.json"))
cl_labels = sorted(set(l for _, l in clinc["train"]))
cl = [{"text": t, "label": l} for t, l in clinc["test"]]
s_clinc = write_jsonl(OUT / "clinc_test.jsonl", cl)

b_rows = [json.loads(l) for l in open(ROOT / "data/banking77_test.jsonl")]
blabels = [l.strip() for l in open(ROOT / "data/banking77_labels.txt")]
s_bank = write_jsonl(OUT / "banking77_test.jsonl",
                     [{"text": r["text"], "label": blabels[r["label"]]} for r in b_rows])

ng = fetch_20newsgroups(subset="test", shuffle=True, random_state=0)
s_ng = write_jsonl(OUT / "news20_test.jsonl",
                   [{"text": t, "label": ng.target_names[l]} for t, l in zip(ng.data, ng.target)])

# fictional synthetic slice (authored templates, disjoint domains)
DOMAINS = {
  "aquarium": {
    "options": {
      "feed_fish": ("scheduled feeding of tank fish", ["feeding time for the reef tank", "the angelfish need their morning pellets", "feeding schedule for the koi pond"]),
      "clean_filter": ("cleaning or replacing aquarium filters", ["the filter is clogged with algae", "water flow through the filter dropped", "the canister filter needs cleaning"]),
      "fix_leak": ("repairing a leak in a tank or pipe", ["water is dripping from the bottom seal", "a crack in the glass is leaking", "the hose connection drips steadily"]),
      "order_supplies": ("ordering aquarium supplies and food stock", ["we are low on fish food flakes", "order more water conditioner bottles", "running out of aquarium test strips"]),
    },
    "templates": [
      "Hi team, {kw}. Please advise.",
      "Urgent: {kw} and it is getting worse by the hour.",
      "I noticed earlier today that {kw}. What should we do?",
      "Third time this week: {kw}. Can someone look into it?",
      "As a visitor I saw that {kw}.",
      "Morning check done — {kw}, otherwise all looks fine.",
    ],
    "extra": ["The tank looks otherwise healthy.", "This is for the public display tank.", "We opened yesterday.", "A school group visits at noon.", ""],
  },
  "bike_share": {
    "options": {
      "lock_bike": ("locking or unlocking a shared bicycle", ["the dock will not release the bike", "I cannot lock the bicycle back into the dock", "the unlock code was rejected twice"]),
      "repair_bike": ("repairing a damaged shared bicycle", ["the chain came off the bike", "brakes squeal and barely stop", "a flat tire on bike number twelve"]),
      "rebalance_station": ("moving bikes between stations to balance availability", ["station four has no bikes left", "all docks are full at the plaza station", "morning rush emptied the university dock"]),
      "report_theft": ("reporting a stolen shared bicycle", ["the bike was taken from outside the cafe", "someone rode off without unlocking", "the bicycle disappeared from the rack overnight"]),
    },
    "templates": [
      "Hello, {kw}.",
      "Ops note: {kw}. Please handle today.",
      "Rider here — {kw}.",
      "Station update: {kw}.",
      "{kw} — can your team sort this out?",
    ],
    "extra": ["Thanks!", "This happened at rush hour.", "Photo attached.", ""],
  },
  "library": {
    "options": {
      "renew_book": ("renewing a borrowed book loan", ["I need more time with this novel", "the loan for my textbook expires Friday", "can I extend the borrowing period"]),
      "reserve_book": ("reserving a book that is currently on loan", ["I want to reserve the new cookbook", "please hold a copy when it returns", "the atlas is checked out but I would like it next"]),
      "pay_fines": ("paying overdue fines", ["I have an overdue fine to settle", "how much do I owe for the late magazine", "paying the fine from last month"]),
      "library_card": ("getting or replacing a library card", ["I lost my library card", "how do I sign up for a card", "my card was damaged and unreadable"]),
    },
    "templates": [
      "Dear library, {kw}.",
      "{kw}. Thank you!",
      "Quick question: {kw}?",
      "Hi, {kw}.",
    ],
    "extra": ["Member since 2019.", "I visit the branch on weekends.", ""],
  },
  "bakery": {
    "options": {
      "order_cake": ("ordering a custom cake", ["I would like a birthday cake for Saturday", "can I order a chocolate layer cake", "pre-ordering a wedding cake tasting"]),
      "report_quality": ("reporting a quality problem with baked goods", ["the croissants arrived stale", "the bread was underbaked inside", "the muffins tasted burnt today"]),
      "wholesale": ("wholesale supply enquiry for cafes", ["our cafe wants daily bread delivery", "wholesale pricing for pastries", "we would like a standing weekly order"]),
      "allergen_info": ("asking about allergens and ingredients", ["does the sourdough contain nuts", "which cakes are gluten free", "allergen list for your menu please"]),
    },
    "templates": [
      "Hello bakery team, {kw}.",
      "{kw}.",
      "Good morning, {kw}?",
    ],
    "extra": ["We are a small cafe nearby.", "For a party of twenty.", ""],
  },
}
rng = random.Random(42)
fic = []
for dom, spec in DOMAINS.items():
    for opt, (desc, kws) in spec["options"].items():
        for i in range(40):
            kw = rng.choice(kws); tpl = rng.choice(spec["templates"]); extra = rng.choice(spec["extra"])
            text = (tpl.format(kw=kw) + (" " + extra if extra else "")).strip()
            fic.append({"text": text, "label": opt, "domain": dom,
                        "options": spec["options"]})
rng.shuffle(fic)
s_fic = write_jsonl(OUT / "fictional.jsonl", fic)

# contamination: word 8-gram overlap vs Banking77 pack-train texts
def ngrams(text, n=8):
    w = text.lower().split()
    return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)} if len(w) >= n else set()
train_rows = [json.loads(l) for l in open(ROOT / "data/banking77_train.jsonl")]
train_grams = set()
for r in train_rows: train_grams |= ngrams(r["text"])
def overlap(rows):
    hit = sum(1 for r in rows if ngrams(r["text"]) & train_grams)
    return {"docs": len(rows), "docs_sharing_8gram_with_packtrain": hit,
            "frac": hit / max(1, len(rows))}
manifest = {
  "version": "sealed-v1",
  "built": "2026-12-11 by eval/sealed_build.py",
  "slices": {"clinc_test": s_clinc, "banking77_test": s_bank, "news20_test": s_ng, "fictional": s_fic},
  "roles": {"clinc_test": "selection-sealed (attempt budget 6; attempt#1 = residual_h3 research)",
            "fictional": "selection-sealed (attempt budget 6)",
            "banking77_test": "reporting-only (used throughout development)",
            "news20_test": "reporting-only"},
  "contamination_vs_banking77_packtrain": {
      "clinc": overlap(cl), "fictional": overlap(fic),
  },
}
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2)[:2000])
print("wrote", OUT / "MANIFEST.json")
