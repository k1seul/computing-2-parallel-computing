#!/usr/bin/env bash
# Build and test CUDA exercises.
#
#   ./check.sh                 test all exercises (your code)
#   ./check.sh 03 07           test only ex03 and ex07
#   ./check.sh -s 07           test the reference solution instead
#   ./check.sh -m 05           also run under compute-sanitizer memcheck
#   ./check.sh -r 05           also run under compute-sanitizer racecheck
#   ./check.sh -v 07           show the full test output even on success
#
# Environment: NVCC (default nvcc), ARCH (default native, e.g. ARCH=sm_75)
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-nvcc}"
ARCH="${ARCH:-native}"
TIMEOUT="${TIMEOUT:-60}"

use_solution=0; memcheck=0; racecheck=0; verbose=0; picks=()
for arg in "$@"; do
    case "$arg" in
        -s|--solution) use_solution=1 ;;
        -m|--memcheck) memcheck=1 ;;
        -r|--racecheck) racecheck=1 ;;
        -v|--verbose) verbose=1 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) picks+=("$arg") ;;
    esac
done

if ! command -v "$NVCC" >/dev/null; then
    echo "nvcc not found. Add CUDA to PATH, e.g. export PATH=/usr/local/cuda/bin:\$PATH"
    exit 2
fi

exercises=()
for dir in "$ROOT"/exercises/ex*/; do
    name="$(basename "$dir")"
    if [ ${#picks[@]} -eq 0 ]; then
        exercises+=("$name")
    else
        for p in "${picks[@]}"; do
            p="${p#ex}"; p="$(printf '%02d' "$((10#$p))" 2>/dev/null || echo "$p")"
            [[ "$name" == ex${p}_* ]] && exercises+=("$name")
        done
    fi
done
[ ${#exercises[@]} -eq 0 ] && { echo "No matching exercises."; exit 2; }

GREEN=$'\e[32m'; RED=$'\e[31m'; YELLOW=$'\e[33m'; RESET=$'\e[0m'
[ -t 1 ] || { GREEN=""; RED=""; YELLOW=""; RESET=""; }

mkdir -p "$ROOT/build"
summary=(); n_fail=0

for ex in "${exercises[@]}"; do
    src="$ROOT/exercises/$ex/exercise.cu"; tag="$ex"
    if [ $use_solution -eq 1 ]; then
        src="$ROOT/solutions/$ex/exercise.cu"; tag="${ex}_solution"
    fi
    bin="$ROOT/build/$tag"
    log="$ROOT/build/$tag.log"

    echo "${YELLOW}>> $tag${RESET}"
    if ! "$NVCC" -O2 -std=c++17 -arch="$ARCH" -lineinfo \
            -I"$ROOT/common" -I"$ROOT/exercises/$ex" \
            -DSTUDENT_SRC="\"$src\"" \
            "$ROOT/exercises/$ex/test.cu" -o "$bin" >"$log" 2>&1; then
        cat "$log"
        summary+=("${RED}BUILD FAIL${RESET}  $tag"); n_fail=$((n_fail+1)); continue
    fi

    timeout "$TIMEOUT" "$bin" >"$log" 2>&1; rc=$?
    if [ $rc -eq 0 ] && [ $verbose -eq 0 ]; then
        grep -E '^\s*\[(PASS|INFO)\]|^---' "$log"
    else
        cat "$log"
    fi
    [ $rc -eq 124 ] && echo "${RED}   timed out after ${TIMEOUT}s (deadlock? infinite loop?)${RESET}"

    status="${GREEN}PASS${RESET}      "
    [ $rc -ne 0 ] && { status="${RED}FAIL${RESET}      "; n_fail=$((n_fail+1)); }

    for tool in memcheck racecheck; do
        [ "$tool" = memcheck ] && [ $memcheck -eq 0 ] && continue
        [ "$tool" = racecheck ] && [ $racecheck -eq 0 ] && continue
        echo "   running compute-sanitizer --tool $tool ..."
        if HARNESS_NO_BENCH=1 compute-sanitizer --tool "$tool" --error-exitcode 99 "$bin" \
                >"$log.$tool" 2>&1; then
            echo "   ${GREEN}$tool: no errors${RESET}"
        else
            grep -E '=========' "$log.$tool" | head -25
            echo "   ${RED}$tool reported errors (full log: build/$tag.log.$tool)${RESET}"
            status="${RED}FAIL($tool)${RESET}"; n_fail=$((n_fail+1))
        fi
    done
    summary+=("$status  $tag")
done

echo
echo "================ summary ================"
printf '%s\n' "${summary[@]}"
echo "========================================="
[ $n_fail -eq 0 ] && echo "${GREEN}All selected exercises passed.${RESET}" \
                 || echo "${RED}$n_fail check(s) failed.${RESET}"
[ $n_fail -eq 0 ]
