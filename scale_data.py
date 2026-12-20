"""Paired counterfactuals and fresh article windows. No model responses used."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import DATA, ROOT, digest, tokens, wiki
from fetch import fetch

OUT = Path("results")
MODELS = ["Qwen2.5-7B", "Mistral-7B-v0.3"]
DEV = "Qwen2.5-0.5B"
FIT = 96
TASKS = ["sentiment", "biology", "geography", "binding", "spatial", "comparison"]
ANSWERS = [
    ("positive", "negative"),
    ("bird", "fish"),
    ("country", "city"),
    ("red", "blue"),
    ("left", "right"),
    ("larger", "smaller"),
]


def pairs(s):
    rows = [tuple(x.split("/")) for x in s.split()]
    assert len(rows) == 32 and all(len(x) == 2 for x in rows)
    assert len({w for r in rows for w in r}) == 64
    return rows


ITEMS = [
    pairs("""
    excellent/terrible wonderful/horrible delightful/miserable fantastic/awful
    brilliant/atrocious great/bad perfect/dreadful impressive/disappointing
    outstanding/abysmal superb/appalling enjoyable/unpleasant marvelous/lousy
    lovely/repulsive amazing/pathetic exceptional/horrendous satisfying/frustrating
    pleasant/ghastly charming/irritating splendid/dismal memorable/forgettable
    remarkable/mediocre refreshing/boring beautiful/ugly extraordinary/disastrous
    magnificent/tragic fabulous/painful incredible/tedious exquisite/disgusting
    terrific/unbearable fascinating/annoying rewarding/depressing good/poor"""),
    pairs("""
    sparrow/salmon robin/tuna eagle/trout penguin/cod
    owl/carp crow/herring pigeon/mackerel swan/sardine
    duck/haddock hawk/halibut falcon/catfish parrot/anchovy
    seagull/goldfish raven/swordfish flamingo/shark goose/barracuda
    ostrich/pike vulture/sturgeon pelican/eel peacock/flounder
    woodpecker/grouper hummingbird/guppy canary/marlin stork/tilapia
    albatross/sawfish parakeet/bass toucan/snapper emu/perch
    puffin/pufferfish kingfisher/clownfish blackbird/sailfish finch/lionfish"""),
    pairs("""
    France/Tokyo Canada/Rome Japan/London Germany/Paris
    Brazil/Madrid Italy/Istanbul Spain/Berlin Australia/Beijing
    Portugal/Boston Norway/Moscow China/Amsterdam Argentina/Vienna
    India/Barcelona Egypt/Helsinki Sweden/Mumbai Greece/Sydney
    Mexico/Seoul Poland/Brussels Kenya/Lisbon Peru/Toronto
    Finland/Chicago Nigeria/Stockholm Chile/Prague Ireland/Cairo
    Morocco/Milan Denmark/Shanghai Austria/Dublin Belgium/Warsaw
    Thailand/Athens Indonesia/Munich Vietnam/Nairobi Colombia/Melbourne"""),
    pairs("""
    ball/cube book/bag dress/coat shirt/hat
    cup/bowl truck/van car/bike pen/pencil
    mug/jar boat/plane carpet/curtain scarf/jacket
    door/window bed/sofa table/chair fork/spoon
    pot/pan cap/shoe plate/tray phone/laptop
    balloon/kite house/shed apple/plum rocket/train
    pillow/blanket envelope/stamp vase/lamp ruler/eraser
    key/lock helmet/belt bench/fence flag/banner"""),
    pairs("""
    Anna/James Peter/Lisa Ben/Ada Sarah/Leo
    John/Emma Paul/Lucy Mark/Susan Kate/Eric
    Alice/Bob Carol/Dan David/Eve Grace/Henry
    Jack/Jill Tom/Mary Nina/Oscar Sam/Tina
    Rose/Victor Helen/George Frank/Laura Harry/Diana
    Max/Ella Alex/Rachel Julia/Mike Clara/Robin
    Oliver/Lily Fred/Sophie Zoe/Adam Bill/Janet
    Colin/Emily Kevin/Amy Isabel/Neil Simon/Jane"""),
    pairs("""
    square/circle triangle/rectangle box/basket diamond/sphere
    tree/bush rock/log bottle/glass drum/bell
    coin/button wheel/tire pumpkin/melon suitcase/trunk
    picture/poster cake/pie keyboard/mouse tower/bridge
    island/lake field/park garage/studio rug/mat
    pillow/cushion disk/ring mirror/frame sofa/desk
    model/statue ship/yacht bookcase/cabinet building/hall
    pool/garden pebble/shell marble/bead star/planet"""),
]

CLASS = [
    (
        "Review: The experience was {x}.\nThe sentiment is",
        "Opinion: It was {x}.\nThe tone of this opinion is",
        'A customer wrote, "The service was {x}."\nThe sentiment of the review is',
        "Movie review: This film was {x}.\nOverall, the sentiment is",
        "Feedback: I found the event {x}.\nThis feedback is",
        "Comment: The entire experience was {x}.\nThe opinion expressed here is",
    ),
    (
        "Bird or fish? The {x} is a type of",
        "The {x} belongs to the category of",
        "Classify the {x} as a bird or a fish. The answer is",
        "In biology, the {x} is a kind of",
        "Choose fish or bird. The {x} is a",
        "The animal known as the {x} is a type of",
    ),
    (
        "{x} is a",
        "Country or city? {x} is a",
        "In geography, {x} is classified as a",
        "Choose city or country. {x} is a",
        "Question: Is {x} a country or a city?\nAnswer: It is a",
        "The place called {x} is a",
    ),
]
REL = [
    (
        "The {a} is {x} and the {b} is {y}. The color of the {q} is",
        "I painted the {a} {x} and the {b} {y}. The {q} is",
        "The {a} is {x}. The {b} is {y}. What color is the {q}? It is",
        "A {x} {a} sits beside a {y} {b}. The {q} is colored",
        "Two items: a {x} {a}, a {y} {b}. The color of the {q} is",
        "The {a} was painted {x} and the {b} was painted {y}. The {q} was painted",
    ),
    (
        "{a} is to the left of {b}. {q} is on the",
        "From left to right: {a}, {b}. {q} is on the",
        "There are two people. {a} is on the left and {b} is on the right. {q} is on the",
        "Left: {a}. Right: {b}. Which side is {q} on? The",
        "Reading from left to right, we see {a} and then {b}. {q} stands on the",
        "{b} stands to the right of {a}. Of the two, {q} is on the",
    ),
    (
        "The {a} is bigger than the {b}. The {q} is",
        "The {b} is smaller than the {a}. The {q} is",
        "The {a} is huge and the {b} is tiny. Of the two, the {q} is",
        "By size, from largest to smallest: {a}, {b}. The {q} is",
        "The {b} is half the size of the {a}. In comparison, the {q} is",
        "The {a} is twice as large as the {b}. Of the pair, the {q} is",
    ),
]


def semantic():
    rows = []
    for start, stop in [(0, 8), (8, 32)]:
        for task, key in enumerate(TASKS):
            for i in range(start, stop):
                t = i % 2 if i < 8 else 2 + (i - 8) % 4
                a, b = ITEMS[task][i]
                for j in (0, 1):
                    if task < 3:
                        text = CLASS[task][t].format(x=(a, b)[j])
                    else:
                        u, v = (a, b) if j == 0 or task == 3 else (b, a)
                        x, y = ("red", "blue") if j == 0 else ("blue", "red")
                        if task == 3 and (i // (2 if i < 8 else 4)) % 2:
                            # Equal numbers of first and second queries within each template.
                            u, v, x, y = v, u, y, x
                        text = REL[task - 3][t].format(a=u, b=v, x=x, y=y, q=a)
                    rows.append(
                        dict(
                            split="fit" if i < 8 else "test",
                            task=key,
                            template=t,
                            item=i,
                            pair=len(rows) // 2,
                            prompt=text,
                            source=ANSWERS[task][j],
                            donor=ANSWERS[task][1 - j],
                        )
                    )
    assert len(rows) == 384 == len({q["prompt"] for q in rows})
    return rows


def semantic_tokens(name):
    tok = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))

    def enc(x):
        return tok.encode(x, add_special_tokens=name == "Mistral-7B-v0.3").ids

    base = []
    labels = []
    for row in semantic():
        prefix = row["prompt"]
        ids = enc(prefix)
        pair = []
        for key in ["source", "donor"]:
            trial = enc(prefix + " " + row[key])
            assert trial[:-1] == ids, (name, prefix, row[key])
            pair.append(trial[-1])
        base.append(ids)
        labels.append(pair)
    lengths = np.array(list(map(len, base)))
    pad = np.zeros((len(base), lengths.max()), dtype=np.int64)
    for i, r in enumerate(base):
        pad[i, -len(r) :] = r
    labels = np.array(labels)
    assert (labels[:, 0] == labels[np.arange(len(labels)) ^ 1, 1]).all()
    return pad, lengths, labels


def articles():
    held = json.loads((OUT / "replication-samples.json").read_text())
    assert digest(DATA / "train.parquet") == held["sha256"]
    seen = {r["article"] for r in held["samples"]}
    w = wiki("train")
    rng = np.random.default_rng(132903)
    ix = rng.choice(
        [i for i, v in enumerate(w) if len(v) >= 200 and i not in seen],
        96,
        replace=False,
    )
    seq = []
    meta = []
    for k in range(0, 96, 2):
        for half in (0, 1):
            for i in ix[k : k + 2]:
                j = int(
                    rng.choice(np.array_split(np.arange(64, len(w[i]) - 1), 2)[half])
                )
                s = " ".join(w[i][j - 64 : j])
                seq.append(s)
                meta.append(
                    dict(
                        article=int(i),
                        end=j,
                        cluster=k // 2,
                        sha256=hashlib.sha256(s.encode()).hexdigest(),
                    )
                )
    assert len({r["sha256"] for r in meta}) == 192
    return seq, meta


def data(name, suite):
    if suite == "semantic":
        rows = semantic()
        assert json.loads((OUT / "scale-prompts.json").read_text()) == rows
        return semantic_tokens(name)
    assert suite == "natural"
    tok = Tokenizer.from_file(str(ROOT / name / "tokenizer.json"))
    seq, meta = articles()
    assert json.loads((OUT / "scale-articles.json").read_text()) == meta
    test = [tok.encode(x, add_special_tokens=False).ids[-32:] for x in seq]
    base = tokens(name)[0][:FIT]
    return np.vstack([base, np.asarray(test)]), np.full(FIT + 192, 32), None


def inputs(name, download):
    spec = json.loads((OUT / "scale-weights.json").read_text())[name]
    for k, sha in spec["files"].items():
        url = "https://huggingface.co/{}/resolve/{}/{}".format(
            spec["repo"], spec["revision"], k
        )
        fetch(url, ROOT / name / k, sha, download)


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        for k, v in (("prompts", semantic()), ("articles", articles()[1])):
            (OUT / ("scale-" + k + ".json")).write_text(json.dumps(v, indent=1) + "\n")
        for name in MODELS:
            ids, lens, labels = data(name, "semantic")
            print(
                name,
                ids.shape,
                lens.min(),
                labels.shape,
                data(name, "natural")[0].shape,
            )
    else:
        for m in [x for x in sys.argv[1:] if x in MODELS] or MODELS:
            inputs(m, "--download" in sys.argv)
