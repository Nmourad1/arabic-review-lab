"""Train and evaluate two small Arabic sentiment classifiers with Python 3.10+."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://huggingface.co/datasets/dralsarrani/AraReview/resolve/84b6c16/"
    "arareviews_clean.csv"
)
DATA_HASH = "f2e0f85c7849f31f489d21d429a5446594b09628aed81b63528341d124d53d3c"
LABELS = ("negative", "positive")
SEED = 42
TRAIN_PER_CLASS = 6000
TEST_PER_CLASS = 1500
MAX_FEATURES = 10000
DIACRITICS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
ARABIC_WORD = re.compile(r"[\u0621-\u063a\u0641-\u064a]+")
LETTER_MAP = str.maketrans("أإآٱىة", "اااايه")


def normalize(text):
    """Return space-separated Arabic tokens after basic spelling normalization."""
    text = DIACRITICS.sub("", text.translate(LETTER_MAP))
    return " ".join(ARABIC_WORD.findall(text))


def stretch(text):
    """Repeat one middle letter of every third eligible word three times."""
    words = text.split()
    eligible = [index for index, word in enumerate(words) if len(word) >= 4]
    for index in eligible[::3]:
        word = words[index]
        middle = len(word) // 2
        words[index] = word[:middle] + word[middle] * 3 + word[middle + 1 :]
    return " ".join(words)


def features(text, kind):
    words = text.split()
    if kind == "words":
        yield from words
        yield from (f"{first} {second}" for first, second in zip(words, words[1:]))
        return

    for word in words:
        padded = "^" + word + "$"
        for size in (3, 4):
            for index in range(len(padded) - size + 1):
                yield padded[index : index + size]


def load_splits(path):
    """Discard conflicting labels and split unique normalized reviews by class."""
    unique = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            text = normalize(row["text"])
            label = row["label"].strip().lower()
            if text and label in LABELS:
                previous_label = unique.setdefault(text, label)
                if previous_label != label:
                    unique[text] = None

    rng = random.Random(SEED)
    train, test = [], []
    for label in LABELS:
        examples = [(text, label) for text, value in sorted(unique.items()) if value == label]
        rng.shuffle(examples)
        end = TRAIN_PER_CLASS + TEST_PER_CLASS
        if len(examples) < end:
            raise ValueError(f"Need at least {end:,} unique {label} examples.")
        train.extend(examples[:TRAIN_PER_CLASS])
        test.extend(examples[TRAIN_PER_CLASS:end])
    return train, test


def train_model(train, kind):
    """Fit multinomial Naive Bayes and store positive-minus-negative log weights."""
    counts = {label: Counter() for label in LABELS}
    for text, label in train:
        counts[label].update(features(text, kind))

    all_counts = counts["negative"] + counts["positive"]
    ranked = sorted(all_counts, key=lambda feature: (-all_counts[feature], feature))
    vocabulary = ranked[:MAX_FEATURES]
    denominator = {
        label: len(vocabulary) + sum(counts[label][feature] for feature in vocabulary)
        for label in LABELS
    }
    weights = {}
    for feature in vocabulary:
        # Add one to each count so a feature missing from one class gets a finite weight.
        negative = (counts["negative"][feature] + 1) / denominator["negative"]
        positive = (counts["positive"][feature] + 1) / denominator["positive"]
        weights[feature] = round(math.log(positive / negative), 8)
    # The training split has equal class counts, so the class-prior log ratio is zero.
    return weights


def score(text, kind, weights):
    return sum(weights.get(feature, 0.0) for feature in features(text, kind))


def evaluate(examples, predict):
    counts = Counter((label, predict(text)) for text, label in examples)
    f1_scores = []
    for label in LABELS:
        correct = counts[label, label]
        other_label = next(other for other in LABELS if other != label)
        denominator = 2 * correct + counts[other_label, label] + counts[label, other_label]
        f1_scores.append(2 * correct / denominator if denominator else 0.0)
    return {
        "macroF1": round(sum(f1_scores) / len(LABELS), 6),
        "matrix": [[counts[actual, prediction] for prediction in LABELS] for actual in LABELS],
    }


def source_file(local_path):
    if local_path is None:
        local_path = ROOT / "data" / "arareviews_clean.csv"
        if not local_path.exists():
            print("Downloading the AraReview CSV...", flush=True)
            local_path.parent.mkdir(exist_ok=True)
            temporary = local_path.with_suffix(".download")
            urlretrieve(DATA_URL, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != DATA_HASH:
                raise ValueError("The downloaded CSV does not match the published snapshot.")
            temporary.replace(local_path)
    if hashlib.sha256(local_path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("Use the pinned AraReview CSV linked in README.md.")
    return local_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to an already downloaded AraReview CSV")
    args = parser.parse_args()

    train, clean = load_splits(source_file(args.data))
    stretched = [(stretch(text), label) for text, label in clean]
    datasets = {"clean": clean, "stretched": stretched}
    result = {
        "trainSize": len(train),
        "testSize": len(clean),
        "stretchedChanged": sum(first[0] != second[0] for first, second in zip(clean, stretched)),
        "seed": SEED,
        "scores": {"baseline": {name: evaluate(rows, lambda _: "negative") for name, rows in datasets.items()}},
    }
    models = {}
    for kind in ("words", "characters"):
        print(f"Training {kind} model...", flush=True)
        weights = train_model(train, kind)
        models[kind] = weights

        def predict(text):
            return "positive" if score(text, kind, weights) > 0 else "negative"

        result["scores"][kind] = {name: evaluate(rows, predict) for name, rows in datasets.items()}

    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    artifact = {"results": result, "models": models}
    javascript = json.dumps(artifact, ensure_ascii=False, separators=(",", ":"))
    (ROOT / "docs" / "model.js").write_text(
        "// Generated by train.py.\nwindow.reviewLab = " + javascript + ";\n", encoding="utf-8"
    )
    for kind, scores in result["scores"].items():
        print(f"{kind:10} clean {scores['clean']['macroF1']:.3f} | stretched {scores['stretched']['macroF1']:.3f}")


if __name__ == "__main__":
    main()
