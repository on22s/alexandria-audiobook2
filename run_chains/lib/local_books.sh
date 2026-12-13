# Repository-local .local_books.tsv has one ID<TAB>value per line.
# Values are literal titles, filenames, or audio|source pairs. Never source it.
get_local_book() {
    local mapping="$1/.local_books.tsv" id value
    if [[ ! -f $mapping || ! -r $mapping ]]; then
        echo "Provide the ignored .local_books.tsv in the repository root for $2." >&2
        return 1
    fi
    while IFS=$'\t' read -r id value || [[ -n $id ]]; do
        value=${value%$'\r'}
        if [[ $id == "$2" && -n $value ]]; then
            printf '%s\n' "$value"
            return 0
        fi
    done < "$mapping"
    echo "Missing $2 in .local_books.tsv." >&2
    return 1
}

get_local_pair() {
    local pair
    pair=$(get_local_book "$1" "${2}_pair") || return 1
    if [[ $pair != ?*'|'?* || ${pair#*|} == *'|'* ]]; then
        echo "Expected audio|source for $2 in .local_books.tsv." >&2
        return 1
    fi
    printf '%s/%s|%s/%s\n' "$AUDIO_DIR" "${pair%%|*}" "$SOURCE_DIR" "${pair#*|}"
}

# Preserve the tracked tag for artifact lookup. Restore only the two input
# paths, and resolve the whole list before a dated chain starts any work.
get_local_dataset_rows() {
    local root=$1 list=$2 python=$3 rows name zip book score title slug
    if [[ $list == *.json ]]; then
        rows=$("$python" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as source:
    for row in json.load(source)["books"]:
        print(row.get("tag", row["dataset"]), row["dataset"], row["book"], sep="\t")
' "$list") || return 1
    else
        rows=$(cat "$list") || return 1
    fi
    while IFS=$'\t' read -r name zip book score; do
        [[ -n $name ]] || continue
        if [[ $zip == local_dataset_*.zip ]]; then
            zip=$(get_local_book "$root" "${zip%.zip}") || return 1
        fi
        if [[ $book == local_source_* ]]; then
            book=$(get_local_book "$root" "$book") || return 1
        elif [[ $book == local_book_* ]]; then
            title=$(get_local_book "$root" "$book") || return 1
            slug=${title,,}
            zip=${zip/"$book"/"${slug// /_}"}
            book=$title
        fi
        printf '%s\t%s\t%s\t%s\n' "$name" "$zip" "$book" "$score"
    done <<< "$rows"
}
