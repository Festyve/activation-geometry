"""Generate paired two-field records, with no model predictions or fitted parameters."""

import json
from itertools import combinations
from pathlib import Path

BASE = Path("results")
LABELS = [
    ("sentiment", "positive", "negative"),
    ("biology", "bird", "fish"),
    ("geography", "country", "city"),
    ("binding", "red", "blue"),
]
WORDS = [
    """faultless/horrid stellar/deplorable flawless/wretched
glorious/rotten inspiring/insulting uplifting/disheartening
superlative/botched joyous/unacceptable warmhearted/cruel
exemplary/hopeless admirable/lamentable majestic/abominable
dazzling/disgraceful enchanting/repellent first-rate/second-rate
impeccable/incompetent captivating/grating triumphant/catastrophic
joyful/joyless witty/humorless elegant/clumsy
commendable/shameful heartwarming/sickening invigorating/exhausting""",
    """heron/barramundi cardinal/bluefish bluebird/walleye
chicken/bream starling/anglerfish magpie/bluegill
nightingale/sunfish mallard/swordtail goldfinch/pollock
ibis/mudskipper hornbill/hake budgerigar/turbot
chickadee/dogfish condor/paddlefish duckling/yellowtail
macaw/whitefish kookaburra/stingray turkey/seahorse
egret/minnow osprey/lamprey dove/lungfish
nightjar/monkfish peafowl/lingcod wren/archerfish""",
    """Iceland/Oslo Malaysia/Ottawa Bangladesh/Zurich
Jamaica/Geneva Albania/Montreal Nepal/Manchester
 Pakistan/Budapest Hungary/Bangkok Romania/Lima
Ukraine/Liverpool Croatia/Florence Bulgaria/Venice
Angola/Osaka Ethiopia/Vancouver Ecuador/Edinburgh
Uruguay/Marseille Tunisia/Baghdad Algeria/Seattle
Senegal/Houston Ghana/Birmingham Venezuela/Dubai
Estonia/Jakarta Latvia/Bremen Lithuania/Hamburg""",
    """badge/button sock/boot crown/ring
canoe/kayak comb/brush pitcher/candle
drawer/cabinet napkin/towel tent/cabin
violin/drum medal/trophy clock/watch
bucket/box mirror/frame cart/wagon
teapot/kettle folder/binder wheel/tire
wallet/purse switch/lever doll/toy
glove/mitten tapestry/blind hatch/gate""",
]
ITEMS = [[tuple(t.split("/")) for t in s.split()] for s in WORDS]


def field(kind, pair, side, style):
    x = pair[side]
    if kind == 0:
        return (
            "Review: " + x + ".",
            ["The review's sentiment is", "The review is best labeled"][style],
        )
    if kind == 1:
        return (
            "Animal: " + x + ".",
            ["This animal is a", "The animal listed is a type of"][style],
        )
    if kind == 2:
        return (
            "Place: " + x + ".",
            ["The listed place is a", "This place is a"][style],
        )
    a, b = pair
    left, right = ("red", "blue") if side == 0 else ("blue", "red")
    return (
        f"Objects: {left} {a}, {right} {b}.",
        [f"The {a} is", f"The color of the {a} is"][style],
    )


def scenarios():
    assert all(
        len(pairs) == 24 and len({t for pair in pairs for t in pair}) == 48
        for pairs in ITEMS
    )
    out = []
    used = [0] * 4
    for tasks in combinations(range(4), 2):
        for j in range(8):
            idx = len(out) // 4
            words = [ITEMS[k][used[k]] for k in tasks]
            for k in tasks:
                used[k] += 1
            for q, k in enumerate(tasks):
                for version in range(2):
                    sides = (version, version ^ (j % 2))
                    fields = [
                        field(task, words[i], sides[i], j // 4)
                        for i, task in enumerate(tasks)
                    ]
                    sentences = [x[0] for x in fields]
                    if (j // 2) % 2:
                        sentences = sentences[::-1]
                    prompt = "\n".join(sentences + [fields[q][1]])
                    key, a, b = LABELS[k]
                    out.append(
                        dict(
                            scenario=idx,
                            combination="+".join(LABELS[t][0] for t in tasks),
                            question=q,
                            version=version,
                            task=key,
                            prompt=prompt,
                            source=(a, b)[sides[q]],
                            donor=(b, a)[sides[q]],
                        )
                    )
    assert len(out) == len({r["prompt"] for r in out}) == 192 and used == [24] * 4
    for i, r in enumerate(out):
        assert r["donor"] == out[i ^ 1]["source"]
        assert r["prompt"].rsplit("\n", 1)[0] == out[i ^ 2]["prompt"].rsplit("\n", 1)[0]
    return out


def encode():
    import numpy as np
    from tokenizers import Tokenizer

    from corpus import ROOT

    rows = scenarios()
    assert rows == json.loads((BASE / "composition-prompts.json").read_text())
    tok = Tokenizer.from_file(str(ROOT / "Mistral-7B-v0.3" / "tokenizer.json"))
    seq = []
    labels = []
    for r in rows:
        p = r["prompt"]
        a = tok.encode(p).ids
        choices = [tok.encode(p + " " + r[k]).ids for k in ("source", "donor")]
        assert all(c[:-1] == a for c in choices)
        labels.append([c[-1] for c in choices])
        seq.append(a)
    lengths = np.array(list(map(len, seq)))
    x = np.zeros((len(rows), max(lengths)), dtype=np.int64)
    for i, a in enumerate(seq):
        x[i, -len(a) :] = a
    return x, lengths, np.array(labels)


if __name__ == "__main__":
    out = scenarios()
    (BASE / "composition-prompts.json").write_text(json.dumps(out, indent=1) + "\n")
    X, N, Y = encode()
    print(X.shape, "verified one-token continuations")
