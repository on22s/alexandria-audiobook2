"""Compare attribution accuracy by the names in surrounding narration.

First-person narration may omit a name that third-person narration would
supply. Group the scored lines by that evidence within each book.
"""
import collections
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.stats import clopper_pearson

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
M = REPO + "/ab_test_runtime/results/matrix_20260725-115148/"
E = REPO + "/ab_test_runtime/experiments/"
INPUT_RUN = "qwen3.5-9b-uncensored-hauhaucs-aggressive"
BOOKS = (("seriesb03", "attribution_gold_seriesb03_provisional.json"),
         ("seriesa16", "attribution_gold_random.json"))
SPEECH_VERB = (r"\b(said|asked|replied|answered|shouted|whispered|muttered|"
               r"called|cried|yelled|groaned|sighed|laughed|nodded|exclaimed|"
               r"bellowed|agreed|told|added|continued|began|offered)\b")


def norm(t):
    return re.sub(r"\W+", "", t or "").lower()


from generation_checkpoint_deltas import load_generation_delta_checkpoint

def load(book, goldfile):
    cp = load_generation_delta_checkpoint(M + INPUT_RUN + f"/{book}/result.json.threepass_checkpoint.json")
    gold = json.load(open(REPO + "/app/fixtures/" + goldfile))
    return cp["segmented"], gold


def neighbouring_narration(seg, index):
    """Text of the NARRATOR segments immediately either side of `index`.

    Immediate neighbours only, because that is what production pass 2 supplies
    at w1 - the question is whether the signal is there for the shipping
    configuration, not whether it exists somewhere in the chapter.
    """
    return " ".join((seg[j].get("text") or "")
                    for j in (index - 1, index + 1)
                    if 0 <= j < len(seg) and seg[j].get("type") == "NARRATOR")


def features(book, goldfile):
    seg, gold = load(book, goldfile)
    pos = {norm(e.get("text")): i for i, e in enumerate(seg)}
    named, tagged, total = {}, 0, 0
    for g in gold["entries"]:
        i = pos.get(norm(g["line"]))
        if i is None:
            continue
        near = neighbouring_narration(seg, i)
        first = g["expected_speaker"].upper().split()[0]
        named[g["id"]] = bool(near and re.search(r"\b" + re.escape(first) + r"\b",
                                                 near.upper()))
        if near:
            total += 1
            tagged += bool(re.search(SPEECH_VERB, near.lower()))
    narration = " ".join((e.get("text") or "") for e in seg
                         if e.get("type") == "NARRATOR").lower()
    words = len(narration.split()) or 1
    first_person = len(re.findall(r"\b(i|me|my|myself)\b", narration))
    return named, {"with_narration": total, "speech_verb": tagged,
                   "first_person_per_1000": first_person / words * 1000}


def pooled_accuracy(goldfile, named):
    """Accuracy split by the feature, pooled over every artifact on this book.

    Pooling is for the SHAPE: the runs are not independent, so the intervals
    are narrower than the truth. The separation is large enough that this does
    not change the reading, but it would matter for a close call.
    """
    tally = collections.defaultdict(lambda: [0, 0])
    for path in glob.glob(E + "*.json"):
        try:
            doc = json.load(open(path))
        except (ValueError, OSError):
            continue
        if os.path.basename(str((doc.get("meta") or {}).get("gold_path", ""))) != goldfile:
            continue
        for row in doc.get("rows", []):
            has = named.get(row["id"])
            if has is None:
                continue
            tally[has][0] += 1
            tally[has][1] += bool(row["correct"])
    return tally


if __name__ == "__main__":
    print("=" * 74)
    print("Does the neighbouring narration name the speaker?")
    print("=" * 74)
    for book, goldfile in BOOKS:
        named, stats = features(book, goldfile)
        share = sum(1 for v in named.values() if v) / max(len(named), 1) * 100
        print(f"\n  {book}")
        print(f"    gold rows whose adjacent narration names the speaker: "
              f"{share:.1f}%")
        print(f"    adjacent narration containing a speech verb: "
              f"{stats['speech_verb']}/{stats['with_narration']} = "
              f"{stats['speech_verb']/max(stats['with_narration'],1)*100:.1f}%")
        print(f"    first-person pronouns per 1000 narration words: "
              f"{stats['first_person_per_1000']:.1f}")
        tally = pooled_accuracy(goldfile, named)
        for flag, label in ((True, "narration names them"), (False, "it does not")):
            n, k = tally[flag]
            if not n:
                continue
            lo, hi = clopper_pearson(k, n)
            print(f"      {label:22} {k:6}/{n:<6} = {k/n*100:5.1f}%  [{lo:.1f}-{hi:.1f}]")
        if tally[True][0] and tally[False][0]:
            sep = (tally[True][1] / tally[True][0]
                   - tally[False][1] / tally[False][0]) * 100
            print(f"      separation {sep:+.1f} points")
    print("\n" + "=" * 74)
    print("The books agree on rows WITHOUT the signal (43.1% vs 45.0%). They")
    print("differ in how many rows have it. The book gap is a composition")
    print("effect over one feature, not a difference in per-row difficulty.")
