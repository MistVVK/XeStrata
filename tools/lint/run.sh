#!/bin/bash
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# Run from the repository root. Tools come from apt and .lint/.
# For --full, XESTRATA_LINT_BUILD selects the build with compile_commands.json (default build/free;
# configure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON). For cuDNN see tools/lint/cudnn-headers.sh.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
C=tools/lint
BUILD=${XESTRATA_LINT_BUILD:-${STRATA_LINT_BUILD:-build/free}}
full=false
base=
usage() {
  echo 'Usage: tools/lint/run.sh [--full] [--base REF | FILE...]
  Check the given paths or changes since HEAD (including new files, excluding deletions).
  --base REF  Include commits since the merge base with REF, plus local changes.
  --full      Also run clang-tidy, cppcheck and mypy; require the selected tools.'
}
while [ "$#" -gt 0 ]; do
  case "$1" in
    --full) full=true ;;
    --base)
      [[ -z $base && -n ${2:-} && $2 != -* ]] || { usage >&2; exit 2; }
      base=$(git merge-base HEAD "$2") || exit 2
      shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done

rules=()
if [ $# -gt 0 ]; then
  [ -z "$base" ] || { usage >&2; exit 2; }
  files=("$@")
else
  base=${base:-HEAD}
  rules=(--base "$base")
  # Check Git's status before reading its output: a failed diff is not an empty diff.
  changed=$(git -c core.quotePath=false diff --name-only --diff-filter=d "$base" --) || exit 2
  new=$(git -c core.quotePath=false ls-files --others --exclude-standard) || exit 2
  mapfile -t files < <(printf '%s\n' "$changed" "$new" | sed '/^$/d' | sort -u)
fi
[ ${#files[@]} -gt 0 ] || { echo "nothing to lint"; exit 0; }
all=("${files[@]}")
# Other projects' files, community benchmark records and license texts are kept as received: gitleaks and reuse only.
# XeStrata's patches in third_party are linted.
mapfile -t files < <(printf '%s\n' "${files[@]}" | while read -r f; do
  case "$f" in ""|third_party/*/*/*|bench/XeStrataBenchResults/*|LICENSES/*)
    case "$f" in third_party/*/*/patches/*) ;; *) continue ;; esac ;;
  esac
  echo "$f"
done)

# Overlap the repository-wide license scan with the file checks, using just one REUSE worker.
REUSE=$(command -v reuse || echo .lint/venv/bin/reuse)
echo "== reuse"
"$REUSE" --no-multiprocessing lint --quiet &
reuse_pid=$!

status=0
run() {   # run NAME TOOL ARGS...: run a lint, or say it is not installed
  local name=$1 tool=$2; shift 2
  if ! command -v "$tool" >/dev/null 2>&1 && [ ! -x "$tool" ]; then
    echo "== $name: skipped ($tool not installed)"
    if $full; then status=1; fi
    return
  fi
  echo "== $name"
  "$tool" "$@" || status=1
}
pick() {  # pick PATTERN: the files whose path matches the extended regex
  printf '%s\n' "${files[@]}" | grep -E "$1" || true
}
code() {  # code PATTERN: as pick, without the lint configurations here (each tool reads its own dialect)
  pick "$1" | grep -v "^$C/" || true
}

mapfile -t patches < <(pick '^third_party/[^/]+/[^/]+/patches/.*\.patch$')
mapfile -t py < <(code '\.py$')
mapfile -t sh < <(pick '\.sh$')
mapfile -t cpp < <(pick '\.(cpp|hpp)$')
mapfile -t cmake < <(pick '(^|/)CMakeLists\.txt$|\.cmake$')
mapfile -t md < <(pick '\.md$')
mapfile -t css < <(pick '\.css$')
mapfile -t js < <(code '\.js$')
mapfile -t html < <(pick '\.html$')
mapfile -t launcher_sync < <(pick '^setup\.py$|^tools/image/install\.py$|^launcher/')
mapfile -t text < <(pick '\.(py|sh|cpp|hpp|cu|h|inc|cmake|md|css|js|html|jinja|txt|toml|ini|yaml|rb|mjs)$|CMakeLists\.txt$')

if [ ${#patches[@]} -gt 0 ]; then
  run "patch changes" python3 "$C/patches.py" "${patches[@]}"
fi
if [ ${#py[@]} -gt 0 ]; then
  run flake8 flake8 --config "$C/flake8.ini" "${py[@]}"
  run ruff .lint/venv/bin/ruff check --quiet --config "$C/ruff.toml" "${py[@]}"
  if $full; then
    run mypy mypy --config-file "$C/mypy.ini" --no-error-summary "${py[@]}"
  else
    echo "== mypy deferred (use --full)"
  fi
fi
[ ${#sh[@]} -gt 0 ] && run shellcheck shellcheck "${sh[@]}"
if [ ${#cpp[@]} -gt 0 ] && ! $full; then
  echo "== clang-tidy and cppcheck deferred (use --full)"
elif [ ${#cpp[@]} -gt 0 ]; then
  CLANG_TIDY=$(find /opt/intel/oneapi/compiler -path '*/bin/compiler/clang-tidy' 2>/dev/null | sort -V | tail -1)
  if [ -n "$CLANG_TIDY" ] && [ -f "$BUILD/compile_commands.json" ]; then
    tidy=("$CLANG_TIDY" --quiet -p "$BUILD" --config-file="$C/clang-tidy.yaml" --warnings-as-errors='*')
    mapfile -t tus < <(python3 -c 'import json, sys; print("\n".join(sorted({e["file"] for e in json.load(open(sys.argv[1]))})))' \
      "$BUILD/compile_commands.json")
    # a source this build does not compile (another GPU maker's, as the AMD-only HIP files on a build without HIP):
    # clang-tidy would guess its command from a neighbor and report the headers it cannot find, so it is left out
    cxx=()
    for f in "${cpp[@]}"; do
      [[ $f == *.cpp ]] || continue
      if grep -qxF "$PWD/$f" <<<"$(printf '%s\n' "${tus[@]}")"; then   # not a pipe: grep -q ends it early
        cxx+=("$f")
      else
        echo "== clang-tidy: $f skipped (not compiled in $BUILD)"
      fi
    done
    mapfile -t hpp < <(printf '%s\n' "${cpp[@]}" | grep '\.hpp$')
    if [ ${#cxx[@]} -gt 0 ]; then
      # Select only these source files. A header filter alone can match an external path containing /src/../.
      line_filter=$(python3 -c 'import json, os, sys; print(json.dumps([{"name": os.path.abspath(f)} for f in sys.argv[1:]]))' \
        "${cxx[@]}")
      run clang-tidy "${tidy[@]}" --header-filter='.*' --line-filter="$line_filter" "${cxx[@]}"
    fi
    # A header is checked inside a source that includes it, with that source's command: alone it gets the command of
    # whichever source's path is nearest, often one without -fsycl, and misses the macros a source defines before the
    # include (strata/kernels/device_arch_tag.hpp).  --line-filter keeps the header's findings only.
    if [ ${#hpp[@]} -gt 0 ]; then
      for h in "${hpp[@]}"; do
        case "$h" in include/*) inc="[<\"]${h#include/}[>\"]" ;; *) inc="\"([^\"]*/)?${h##*/}\"" ;; esac
        tu=$(grep -l -E "^#include $inc" "${tus[@]}" 2>/dev/null | head -n 1)
        if [ -z "$tu" ]; then   # a header only another header includes (a shape's in layout.hpp): a source of that one
          while read -r p; do
            tu=$(grep -l -E "^#include [<\"]${p#include/}[>\"]" "${tus[@]}" 2>/dev/null | head -n 1)
            [ -n "$tu" ] && break
          done < <(grep -rl -E "^#include $inc" include 2>/dev/null)
        fi
        if [ -n "$tu" ]; then
          run "clang-tidy $h (in ${tu#"$PWD"/})" "${tidy[@]}" --header-filter='.*' --line-filter="[{\"name\":\"$PWD/$h\"}]" "$tu"
        else
          run "clang-tidy $h" "${tidy[@]}" --header-filter='.*' --line-filter="[{\"name\":\"$PWD/$h\"}]" "$h"
        fi
      done
    fi
  else
    echo "== clang-tidy: needs oneAPI's clang-tidy and $BUILD/compile_commands.json" >&2
    status=1
  fi
  run cppcheck cppcheck -j"$(nproc)" --quiet --error-exitcode=1 --std=c++20 --enable=warning,performance \
    --library="$C/cppcheck.cfg" --suppress=missingIncludeSystem --suppress=noCopyConstructor --suppress=noOperatorEq \
    "${cpp[@]}"
fi
[ ${#cmake[@]} -gt 0 ] && run cmake-lint cmake-lint -c "$C/cmake-format.py" -- "${cmake[@]}"
if [ ${#md[@]} -gt 0 ]; then
  run markdownlint mdl --style "$C/mdl_style.rb" "${md[@]}"
  run lychee .lint/bin/lychee --offline --no-progress "${md[@]}"
fi
[ ${#css[@]} -gt 0 ] && run stylelint .lint/node_modules/.bin/stylelint --config "$C/stylelint.config.mjs" \
  --config-basedir .lint "${css[@]}"
[ ${#js[@]} -gt 0 ] && run eslint eslint --no-eslintrc -c "$C/eslintrc.js" "${js[@]}"
for f in "${html[@]}"; do run "tidy $f" tidy -config "$C/tidy.conf" -errors -quiet "$f"; done
[ ${#text[@]} -gt 0 ] && run codespell codespell --config "$C/codespell.cfg" "${text[@]}"
for f in "${all[@]}"; do
  [ -f "$f" ] || continue
  gitleaks detect --no-git --redact --no-banner --exit-code 1 --source "$f" >/dev/null 2>&1 \
    || { echo "== gitleaks: a possible secret in $f (gitleaks detect --no-git --redact --source $f)"; status=1; }
done
# upstream's name where a user reads XeStrata's (messages, environment variables, programs, documents)
if [ ${#files[@]} -gt 0 ]; then
  echo "== upstream's name"
  python3 "$C/upstream_name.py" "${files[@]}" || status=1
  echo "== repository rules"
  python3 "$C/repo_rules.py" "${rules[@]}" -- "${files[@]}" || status=1
  if [ ${#launcher_sync[@]} -gt 0 ]; then
    echo "== launcher i18n"
    python3 tools/launcher_i18n.py || status=1
  fi
  # Each file's SPDX header against where its code comes from (AGENTS.md, Licenses).
  echo "== license classes"
  python3 tools/license_class.py "${files[@]}" || status=1
fi
wait "$reuse_pid" || status=1
exit $status
