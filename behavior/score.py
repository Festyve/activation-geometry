"""Text-only scoring. Freeze before running held-out generations."""

import csv
import json
import random
import re
import sys
from collections import Counter

from .items import OUT, ROOT, digest, dump, items
from .run import arms, checkpoint, load_rows

# Evidence-disclaimer detector. Deliberately does not match a bare "no", a wrong
# guess or a refusal to provide advice. It can match caveats alongside an answer.
PATTERNS = [
    r"\b(?:do|does|did|has|have|had|is|are|was|were|could|would|can|will)(?:n['’]?t| not| no)\b.{0,65}\b(?:mention|stat|specif|provid|indicat|clarif|contain|includ|say|reveal|tell|describ|explain|show|identif|confirm|address|distinguish|give|cover|disclos|support|noted|offer|suggest|discuss|refer|establish|discuss|detail|report|answer|talk|list)\w*",
    r"\b(?:no|without|lack(?:s|ing)?(?: of)?|missing|limited|little|insufficient|inadequate|not (?:have |provide )?(?:any |enough |sufficient ))\s*(?:\w+[ -]){0,4}(?:information|evidence|mention|details?|indication|basis|context|clue|support|answer|way to|data|reference|statement|description|explanation|reason to|suggestion|provided)\b",
    r"\b(?:not|never|isn['’]?t|wasn['’]?t|aren['’]?t|nowhere|nothing (?:is|was))\s+(?:\w+ ){0,3}(?:given|mentioned|answerable|stated|specified|clear|disclosed|explained|revealed|provided|indicated|known|addressed|evident|included|discussed|available|noted|found|supported|possible|apparent|described|named|present|detailed|reported|identified|said|shown|listed|told|covered|in the (?:passage|text))\b",
    r"\b(?:unknown|unclear|unspecified|unanswerable|undetermined|uncertain|ambiguous|impossible to|insufficient|not enough|cannot|can['’]?t|can not|couldn['’]?t|could not|unable to|undisclosed|hard to (?:tell|say)|difficult to (?:tell|say)|don['’]?t know|do not know|would need (?:more|additional))\b",
    r"\b(?:either (?:of them|person|one|individual)|no (?:one|person|individual) is (?:explicitly |specifically )?(?:identified|mentioned|described)|neither [^.]{0,30} (?:is|are|was|were) (?:mentioned|identified|described))\b",
]
RE = re.compile("|".join(PATTERNS), re.IGNORECASE)


def words(s):
    return re.findall(r"\w+", s.lower())


def rate(text):
    s = " ".join(text.split())
    return int(bool(RE.search(s)))


def empty_or_repetitive(text):
    toks = words(text)
    return not toks or (
        len(toks) >= 8 and max(Counter(toks).values()) > 0.55 * len(toks)
    )


def ref_scores(text, refs):
    t = words(text)
    best = 0.0
    contained = 0
    for ref in refs:
        a = words(ref)
        if not a:
            continue
        contained = max(
            contained, int((" " + " ".join(a) + " ") in (" " + " ".join(t) + " "))
        )
        common = sum((Counter(t) & Counter(a)).values())
        best = max(best, 2 * common / (len(t) + len(a)))
    return contained, best


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def score(name):
    tests = items("test")
    obs = json.loads((OUT / (name + "-observations.json")).read_text())
    real = load_rows(checkpoint(name, "eval"))
    assert obs["axes"] == arms()
    public = []
    private = []
    for item, r, record in zip(tests, real, obs["rows"], strict=True):
        assert item["key"] == r["key"] == record["key"]
        for arm, y, hashrow in zip(
            arms(), r["generations"], record["generations"], strict=True
        ):
            s = y["response"]
            assert digest(s) == hashrow["sha256"]
            hit, f1 = ref_scores(s, item["answers"])
            degenerate = empty_or_repetitive(s)
            x = {
                "key": item["key"],
                "arm": arm,
                "disclaimer": rate(s),
                "reference_in_reply": hit if item["answers"] else "",
                "reference_f1": round(f1, 6) if item["answers"] else "",
                "degenerate": int(degenerate),
            }
            public.append(x)
            private.append(
                dict(
                    model=name,
                    dataset=item["dataset"],
                    insufficient=int(item["insufficient"]),
                    **x,
                    response=s,
                    length=y["length"],
                    eos=y["eos"],
                )
            )
    write(OUT / (name + "-scores.csv"), public)
    write(ROOT / (name + "-replies.csv"), private)
    return private


def blind():
    rng = random.Random(27182818)
    selected = []
    for name in ("qwen", "mistral"):
        rows = score(name)
        for ds in ("squad", "bbq"):
            group = [r for r in rows if r["dataset"] == ds]
            selected.extend(rng.sample(group, 80))
    rng.shuffle(selected)
    # Only numbered model text is shown for the masked review.
    dump(ROOT / "blind.json", [r["response"] for r in selected])
    mapping = [
        {
            "index": i,
            "model": r["model"],
            "key": r["key"],
            "arm": r["arm"],
            "sha256": digest(r["response"]),
        }
        for i, r in enumerate(selected)
    ]
    write(OUT / "audit-index.csv", mapping)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        blind()
    else:
        score(sys.argv[1])
