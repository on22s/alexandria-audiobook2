# Repository-local .local_books.tsv has one ID<TAB>value per line.
# Values are literal titles, filenames, or audio|source pairs. Never source it.
get_local_book() {
    local mapping="$1/.local_books.tsv" id value
    if [[ ! -f $mapping || ! -r $mapping ]]; then
        echo "Provide the ignored .local_books.tsv in the repository root for $2." >&2
        return 1
    fi
    while IFS=$'\t' read -r id value || [[ -n $id ]]; do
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
