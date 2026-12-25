"""Check whether attribution errors follow the order of dialogue turns.

Compare predictions with adjacent and nearby speakers. Compute the same
buckets on correct answers to control for scenes with few speakers.
"""
import argparse, collections, glob, json, os, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
APP = REPO + "/app/"
sys.path.insert(0, APP)
from experiments.scoring import alias_groups, same_speaker

M = REPO + "/ab_test_runtime/results/matrix_20260725-115148/"
INPUT_RUN = "qwen3.5-9b-uncensored-hauhaucs-aggressive"
LEDGER = REPO + "/ab_test_runtime/experiments"
BOOKS = ("seriesb03", "setcx18", "seriesa16", "seriesd3")
SPECIAL = {"UNKNOWN", "UNNAMED", "NOT_DIALOGUE"}


def norm(t):
    return re.sub(r"\W+", "", t or "").lower()


from generation_checkpoint_deltas import load_generation_delta_checkpoint

def book_context(book):
    """Scored lines in reading order, with their gold speakers."""
    path = APP + f"fixtures/attribution_gold_{book}.json"
    if not os.path.exists(path):
        return None
    gold = json.load(open(path))
    seg = load_generation_delta_checkpoint(M + INPUT_RUN + f"/{book}/result.json.threepass_checkpoint.json")["segmented"]
    occ = collections.Counter(norm(e.get("text")) for e in seg)
    pos = {}
    for index, entry in enumerate(seg):
        key = norm(entry.get("text"))
        if occ[key] == 1:
            pos[key] = index
    rows = []
    for g in gold["entries"]:
        if g["expected_speaker"].upper() in SPECIAL:
            continue
        key = norm(g["line"])
        if key in pos:
            rows.append((pos[key], g["id"], g["expected_speaker"].upper()))
    rows.sort()
    order = {gid: i for i, (_, gid, _) in enumerate(rows)}
    truth = [spk for _, _, spk in rows]
    return {"order": order, "truth": truth, "groups": alias_groups(gold)}


def bucket(index, predicted, ctx):
    truth, groups = ctx["truth"], ctx["groups"]
    if index > 0 and same_speaker(truth[index - 1], predicted, groups):
        return "prev speaker"
    if index + 1 < len(truth) and same_speaker(truth[index + 1], predicted, groups):
        return "next speaker"
    lo, hi = max(0, index - 3), min(len(truth), index + 4)
    for j in range(lo, hi):
        if j != index and same_speaker(truth[j], predicted, groups):
            return "nearby"
    return "unrelated"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", default="lora")
    ap.add_argument("--out", default=LEDGER + "/offbyone_turns.json")
    args = ap.parse_args()

    ctxs = {b: book_context(b) for b in BOOKS}
    ctxs = {b: c for b, c in ctxs.items() if c}
    wrong = collections.Counter()
    right = collections.Counter()
    per_book = collections.defaultdict(collections.Counter)

    paths = sorted(glob.glob(LEDGER + "/lora_serving_eval__*.json"))
    if not paths:
        print("no lora_serving_eval artifact yet")
        return
    for path in paths:
        doc = json.load(open(path))
        for row in doc["rows"]:
            if row["arm"] != args.arm:
                continue
            book, _, gid = row["id"].partition(":")
            ctx = ctxs.get(book)
            predicted = (row.get("predicted") or "").upper()
            if not ctx or not predicted or gid not in ctx["order"]:
                continue
            index = ctx["order"][gid]
            b = bucket(index, predicted, ctx)
            if row.get("correct"):
                right[b] += 1
            else:
                wrong[b] += 1
                per_book[book][b] += 1

    total_wrong = sum(wrong.values())
    total_right = sum(right.values())
    if not total_wrong:
        print("no wrong answers found")
        return

    print(f"{args.arm} arm: {total_wrong} wrong predictions with a speaker, "
          f"{total_right} right\n")
    print(f"  {'bucket':16}{'wrong':>8}{'of wrong':>11}"
          f"{'right':>8}{'of right':>11}{'lift':>8}")
    order = ["prev speaker", "next speaker", "nearby", "unrelated"]
    for b in order:
        w = wrong[b] / total_wrong
        r = right[b] / max(total_right, 1)
        print(f"  {b:16}{wrong[b]:8}{w*100:10.1f}%{right[b]:8}{r*100:10.1f}%"
              f"{(w-r)*100:+8.1f}")

    adjacent = (wrong["prev speaker"] + wrong["next speaker"]) / total_wrong
    adjacent_right = (right["prev speaker"] + right["next speaker"]) / max(total_right, 1)
    print(f"\n  adjacent-turn share: wrong {adjacent*100:.1f}% vs "
          f"right {adjacent_right*100:.1f}%  ({(adjacent-adjacent_right)*100:+.1f})")

    print("\n  per book, wrong answers only")
    print(f"  {'book':18}" + "".join(f"{b[:11]:>13}" for b in order))
    for book in sorted(per_book):
        print(f"  {book:18}" + "".join(f"{per_book[book][b]:13}" for b in order))

    if adjacent - adjacent_right > 0.10:
        print("\n  -> Wrong answers land on an adjacent turn far more often "
              "than right ones\n     do. That is a PARITY error: the model has "
              "the conversation and the\n     wrong phase. A correction that "
              "detects alternation and shifts it is\n     worth building, and "
              "it would address many errors at once.")
    else:
        print("\n  -> Wrong answers are no more adjacent than right ones, so "
              "the pattern is\n     the book's two-hander structure rather "
              "than a systematic phase error.\n     No parity fix exists; the "
              "remaining core is genuinely hard.")

    json.dump({"arm": args.arm, "wrong": dict(wrong), "right": dict(right),
               "per_book": {b: dict(c) for b, c in per_book.items()}},
              open(args.out, "w"), indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
