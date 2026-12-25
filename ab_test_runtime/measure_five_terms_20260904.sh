#!/usr/bin/env bash
# Measure the five shipped-book loanwords goal 5.5 still needs.
#
# Of 18 terms, the review excluded 9 names, 1 place, 1 idiom and 2 sound
# effects. Run the 5 remaining terms in two passes to preserve their verdicts.
# A minimum of 20 books would drop terms that occur in only 4 or 6 books.
set -uo pipefail
R=/home/fakemitch/pinokio/api/alexandria-audiobook2.git
cd "$R"
C="$R/ab_test_runtime/five_terms_candidates.json"
test -s "$C" || { echo "candidates file missing"; exit 1; }

for verdict in ja unattributed; do
    out="$R/ab_test_runtime/experiments/respelling_five_terms_${verdict}.json"
    [ -s "$out" ] && { echo "SKIP $verdict"; continue; }
    echo "=== $verdict $(date -Is)"
    ./app/env/bin/python -u app/experiments/measure_respellings.py \
        --candidates "$C" --verdict "$verdict" --min-books 1 \
        --work "$R/ab_test_runtime/respelling_five_${verdict}" \
        --out "$out" > "/tmp/five_${verdict}.log" 2>&1
    rc=$?
    echo "[$(date -Is)] DONE $verdict rc=$rc"
done
echo "COMPLETE $(date -Is)" | tee "$R/ab_test_runtime/five_terms.complete"
