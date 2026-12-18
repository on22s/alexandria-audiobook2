#!/usr/bin/env bash
# Unslop prose check (agent-side, not CI). See tools/vale/check.py for the modes.
# ARGV0 is unset because T3's zsh exports it and Python then cannot find its
# own install (GUIDE "What goes wrong without it").
unset ARGV0
exec python3 "$(dirname "$0")/check.py" "$@"
