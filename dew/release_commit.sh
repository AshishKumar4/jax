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
