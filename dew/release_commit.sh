#!/usr/bin/env bash
# release_commit.sh: RELEASE, a release of GITHUB_REPOSITORY, names COMMIT, the commit the wheels about to attach to
# it were built from, or no wheel attaches: its tag read through to its commit, or, for a draft, whose tag is made
# as it is published, its target. No attach makes a release: one an attach made was tagged at the default branch's
# tip, not at its wheels' commit (plugin-0.12.2.post18), so a release is made at its commit before any attach, and
# an attach refused for want of one attaches when it is run again.
set -euo pipefail
: "${RELEASE:?the release}" "${COMMIT:?the commit the wheels were built from}" "${GITHUB_REPOSITORY:?}"
gh release view "$RELEASE" -R "$GITHUB_REPOSITORY" > /dev/null 2>&1 ||
  { echo "::error::no $RELEASE: it is made at $COMMIT, the commit its wheels were built from, before any attaches"; exit 1; }
if found=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/tags/$RELEASE" --jq '.object.type + " " + .object.sha' 2> /dev/null); then
  read -r kind named <<< "$found"
  [ "$kind" != tag ] || named=$(gh api "repos/$GITHUB_REPOSITORY/git/tags/$named" --jq .object.sha)
else
  named=$(gh release view "$RELEASE" -R "$GITHUB_REPOSITORY" --json targetCommitish --jq .targetCommitish)
fi
[ "$named" = "$COMMIT" ] ||
  { echo "::error::$RELEASE names ${named:-no commit}, not $COMMIT, the commit its wheels were built from"; exit 1; }
echo "$RELEASE names $COMMIT"

# With asset names, attach only missing files. A version's published names are immutable.
# Give gh the whole batch, then check GitHub's own digests, including a concurrent attach.
if (( $# )); then
  inventory() {
    gh api "repos/$GITHUB_REPOSITORY/releases/tags/$RELEASE" \
      --jq '.assets[] | select(.state == "uploaded") | [.name, .digest] | @tsv'
  }
  scan() {
    local file have assets
    assets=$(inventory)
    missing=()
    for file in "$@"; do
      have=$(awk -v file="$file" '$1 == file {print $2}' <<< "$assets")
      if [[ -z $have ]]; then
        missing+=("$file")
      elif [[ $have != "${wanted[$file]}" ]]; then
        echo "::error::$file on $RELEASE has $have, expected ${wanted[$file]}"
        exit 1
      fi
    done
  }
  declare -A wanted
  for file in "$@"; do
    sum=$(sha256sum "$file")
    wanted[$file]="sha256:${sum%% *}"
  done
  scan "$@"
  if (( ${#missing[@]} )); then
    gh release upload "$RELEASE" -R "$GITHUB_REPOSITORY" "${missing[@]}" ||
      echo "::warning::Upload reported an error. Checking for a concurrent publisher."
    scan "$@"
    if (( ${#missing[@]} )); then
      echo "::error::$RELEASE has no verified upload of ${missing[*]}"
      exit 1
    fi
  fi
fi
