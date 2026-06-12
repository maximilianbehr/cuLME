#!/usr/bin/env bash
# host code coverage report of the culme library
#
# usage:
#   cmake -S . -B build-cov -DCULME_COVERAGE=ON [-DCMAKE_CUDA_ARCHITECTURES=...]
#   cmake --build build-cov -j
#   (cd build-cov && ctest)            # or run ./test_culme / examples directly
#   tests/coverage_report.sh build-cov
#
# gcov only sees the host compiler passes, device kernel bodies are not
# instrumented; the annotated per-file .gcov sources are kept in
# <build-dir>/coverage for inspection of the uncovered branches
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${1:-build-cov}
[[ "$BUILD" = /* ]] || BUILD="$ROOT/$BUILD"
OBJDIR="$BUILD/CMakeFiles/culme.dir/src"

if ! ls "$OBJDIR"/*.gcno >/dev/null 2>&1; then
    echo "error: no .gcno files in $OBJDIR" >&2
    echo "       configure with -DCULME_COVERAGE=ON and rebuild" >&2
    exit 1
fi
if ! ls "$OBJDIR"/*.gcda >/dev/null 2>&1; then
    echo "error: no .gcda files in $OBJDIR" >&2
    echo "       run the tests in the coverage build first (ctest or ./test_culme)" >&2
    exit 1
fi

# one gcov run per translation unit into its own directory, otherwise the
# .gcov files of shared headers overwrite each other and the merge is lost
OUT="$BUILD/coverage"
rm -rf "$OUT"
mkdir -p "$OUT"
cd "$OUT"
for obj in "$OBJDIR"/*.cu.o; do
    sub=$(basename "$obj" .cu.o)
    mkdir -p "$sub"
    (cd "$sub" && gcov -b -o "$OBJDIR" "$obj" >/dev/null 2>&1) || true
done

ROOT="$ROOT" python3 - <<'EOF'
import glob, os, re

root = os.environ["ROOT"] + os.sep
# line counts per project source file, merged over all translation units
# (headers appear in several objects), a line counts as covered if any
# unit executed it
files = {}
for g in glob.glob("*/*.gcov"):
    src = None
    with open(g, errors="replace") as fh:
        for line in fh:
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            count, lineno = parts[0].strip(), parts[1].strip()
            if lineno == "0":
                if parts[2].startswith("Source:"):
                    src = parts[2][len("Source:"):].strip()
                    if not src.startswith(root):
                        src = None
                        break
                continue
            if src is None or count == "-":
                continue
            hits = 0 if count in ("#####", "=====") else int(count.replace("*", ""))
            d = files.setdefault(src, {})
            n = int(lineno)
            d[n] = max(d.get(n, 0), hits)

print(f"{'file':<44} {'lines':>6} {'cov':>6} {'%':>7}")
print("-" * 66)
tot = cov = 0
for src in sorted(files):
    d = files[src]
    c = sum(1 for h in d.values() if h > 0)
    tot += len(d)
    cov += c
    pct = 100.0 * c / len(d) if d else 0.0
    print(f"{os.path.relpath(src, root):<44} {len(d):>6} {c:>6} {pct:>6.1f}%")
print("-" * 66)
print(f"{'total':<44} {tot:>6} {cov:>6} {100.0 * cov / tot if tot else 0.0:>6.1f}%")
print(f"\nannotated sources: {os.getcwd()}/<unit>/*.gcov")
EOF
