#!/usr/bin/env bash
# A post release of the stack, composed and published in one run: the newest published release branch, the
# reviewed and green commits it gains in their order on top of it, the version bumped, its release branch pushed,
# patch-stack.yml asked to publish it from there (`from`), its own run (by the token its name carries) watched to
# its end, and only then the stack branch moved forward to it. Any step that fails ends the run there: one before
# the push leaves the fork as it was, so no push or publish follows a broken step (Main, 2026-10-30: a typed chain
# pushed a half-composed post40 and began its publish); a red stage leaves the stack branch where it was and the
# release branch at the composition, which a tag keeps (failed/NEW-SHA) while the branch goes, so NEW is composed
# again from the fixed commits with nothing moved back (2026-11-17: post105's red stage left the stack branch at it,
# and moving it back was a rewrite of pushed history). No push here is a force or passes over a hook.
#
#   dew/release.sh CHECKOUT BASE NEW MESSAGE COMMIT...
#
# CHECKOUT is a clone of the fork with `origin` its remote; BASE the published release it grows from
# (0.12.0.1.post39), NEW the release it makes (0.12.0.1.post40), MESSAGE the release commit's message, and each
# COMMIT a commit or a range (`A..B`) the fork holds, picked in order. RUNNER names run_hooked.sh, which makes every
# commit on armada through the fork's own commit hook, taking RUNNER_LOCK, the lane's armada lock: the PC's clone
# makes none. The stack branch must be at BASE's release branch (a line without one: UPSTREAM_BASE, below), and
# NEW's must not exist yet. BUILT_AT, where set, the commit its native wheels were built at, which the composition
# must equal but for its version.
#
# UPSTREAM_BASE, where set, is the upstream jax-ml/jax commit (40 hex) a line is built on where upstream has released
# no version of it (patch-stack.yml's `base`). The line's newest published release is its source of truth: the
# script neither checks a stack branch nor moves one (vRELEASE-cache-key-pool-fingerprints, where it exists, is off
# the line). BASE must be published on that base: its staged release jax-BASE holds BASE's jax wheel and names
# UPSTREAM_BASE as its `Base:`, its tag is at release/BASE, and release/BASE contains UPSTREAM_BASE. NEW must be
# BASE's next post release, so two runs from the same BASE contend for the one release branch, and origin must hold
# no release/RELEASE.postN past BASE. The publish names the base.
#
# Each release grows from the one before, which it holds whole, so neither branch moves but forward (owner,
# 2026-10-31; Main, 2026-11-03: post46's composition, rebuilt under post45's release commit, was a force push): each
# commit it gains is a carried patch family's (its subject "[stack] NAME: ...") or a repair of one (a
# `git commit --fixup` of it, kept as its own commit), and its release commit sets the version, last.
set -euo pipefail

checkout=$1 base=$2 new=$3 message=$4
shift 4
: "${RUNNER:?release.sh: RUNNER names run_hooked.sh, which commits through the hooks of the fork on armada}"
: "${RUNNER_LOCK:?release.sh: RUNNER_LOCK names this lane armada lock, which the runner takes}"
if (( $# == 0 )); then
  echo "release.sh: name the commits $new gains" >&2
  exit 2
fi
release=${base%.post*}
upstream=${UPSTREAM_BASE:-}
if [[ -n $upstream && ! $upstream =~ ^[0-9a-f]{40}$ ]]; then
  echo "release.sh: UPSTREAM_BASE is an upstream commit's 40 hex, not $upstream" >&2
  exit 2
fi
if [[ -z $upstream ]]; then
  stack=v$release-cache-key-pool-fingerprints
  stays="the stack branch stays at release/$base"
else
  stack=
  stays="release/$base stays the line's newest"
fi

# The branches as origin holds them now, wherever the clone last saw them.
git -C "$checkout" fetch -q origin "+refs/heads/release/$base:refs/remotes/origin/release/$base" \
  ${stack:+"+refs/heads/$stack:refs/remotes/origin/$stack"}
published=$(git -C "$checkout" rev-parse "origin/release/$base")
if [[ -n $stack ]]; then
  if [[ $(git -C "$checkout" rev-parse "origin/$stack") != "$published" ]]; then
    echo "release.sh: $stack is not at release/$base ($published)" >&2
    exit 1
  fi
else
  if [[ $new != "$release.post$(( ${base##*.post} + 1 ))" ]]; then
    echo "release.sh: $new is not $base's next post release" >&2
    exit 1
  fi
  # A base the clone does not hold reads as not built on, never as passed.
  if ! git -C "$checkout" merge-base --is-ancestor "$upstream" "$published" 2> /dev/null; then
    echo "release.sh: release/$base is not built on UPSTREAM_BASE $upstream" >&2
    exit 1
  fi
  # BASE published: its staged release's jax wheel and `Base:` line, and its tag at release/BASE. A release
  # branch alone is no publish (a run that ended unread leaves its branch).
  staged=$(gh release view "jax-$base" -R AshishKumar4/jax --json assets,body \
    --jq '.assets[].name, (.body | split("\n")[] | select(startswith("Base: ")))') ||
    { echo "release.sh: jax-$base's staged release could not be read" >&2; exit 1; }
  if ! grep -Fxq "jax-$base-py3-none-any.whl" <<< "$staged" || ! grep -Fxq "Base: $upstream" <<< "$staged"; then
    echo "release.sh: jax-$base is not staged with its jax wheel on UPSTREAM_BASE $upstream" >&2
    exit 1
  fi
  tagged=$(git -C "$checkout" ls-remote origin "refs/tags/jax-$base") ||
    { echo "release.sh: origin's tag jax-$base could not be read" >&2; exit 1; }
  if [[ ${tagged%%[[:space:]]*} != "$published" ]]; then
    echo "release.sh: the tag jax-$base is not at release/$base ($published)" >&2
    exit 1
  fi
  # BASE the line's newest: origin holds no release/RELEASE.postM past it.
  listed=$(git -C "$checkout" ls-remote --heads origin "refs/heads/release/*") ||
    { echo "release.sh: origin's release branches could not be read" >&2; exit 1; }
  pattern="^refs/heads/release/${release//./\\.}\\.post([0-9]+)\$"
  while read -r _ ref; do
    if [[ $ref =~ $pattern ]] && (( BASH_REMATCH[1] > ${base##*.post} )); then
      echo "release.sh: ${ref#refs/heads/} is past release/$base, the line's newest" >&2
      exit 1
    fi
  done <<< "$listed"
fi
# ls-remote says 2 where the ref is absent; anything else is a ref there or a remote not read.
status=0
git -C "$checkout" ls-remote --exit-code origin "refs/heads/release/$new" > /dev/null || status=$?
if (( status != 2 )); then
  echo "release.sh: release/$new exists already, or origin could not be read ($status)" >&2
  exit 1
fi

# The commits it gains, in order, by full sha (a range its commits oldest first), each a family's or a fixup of one.
picks=()
for commit in "$@"; do
  if [[ $commit == *..* ]]; then
    mapfile -t more < <(git -C "$checkout" rev-list --reverse "$commit")
    picks+=("${more[@]}")
  else
    picks+=("$(git -C "$checkout" rev-parse --verify "$commit^{commit}")")
  fi
done
git -C "$checkout" fetch -q origin
for pick in "${picks[@]}"; do
  # The runner fetches each pick from the fork by its sha: one origin holds on no branch fails here, not minutes into
  # its task (review).
  if [[ -z $(git -C "$checkout" branch -r --contains "$pick") ]]; then
    echo "release.sh: ${pick:0:10} is on no branch of origin: push it first" >&2
    exit 1
  fi
  subject=$(git -C "$checkout" log -1 --format=%s "$pick")
  if ! grep -Eq '^(fixup! )?\[stack\] ' <<< "$subject"; then
    echo "release.sh: a commit is neither a family's nor a fixup of one: ${pick:0:10} $subject" >&2
    exit 1
  fi
done

work=$(mktemp -d) said=$(mktemp)
cleaned() { git -C "$checkout" worktree remove --force "$work" 2> /dev/null || rm -rf "$work"; rm -f "$said" "$work.patch"; }
trap cleaned EXIT
git -C "$checkout" worktree add -q --detach "$work" "$published"
# The version a release commit of its own sets on top, as a patch: no commit is made here.
# The versions as literal strings: a dot in one matches only a dot.
sed -i "s/^_release_version: str | None = \"${base//./\\.}\"\$/_release_version: str | None = \"$new\"/" \
  "$work/jax/version.py"
grep -Fqx "_release_version: str | None = \"$new\"" "$work/jax/version.py"
printf '%s\n' "$message" > "$said"
git -C "$work" diff | "$(dirname "$RUNNER")/as_patch.sh" "$said" > "$work.patch"
# Composed on armada through the fork's own commit hook, never committed here (RUNNER, run_hooked.sh: Main,
# 2026-11-17, the PC's clone refuses every commit): the picks onto the published release, then the release commit,
# fetched into the checkout as refs/hooked/LABEL. A refusal, a pick that does not apply, or a run that did not end
# stops here, with nothing pushed.
ran=$("$RUNNER" "--into=$checkout" "--lock=$RUNNER_LOCK" "rel-$new-$(date +%s)" "$published" \
  "${picks[@]/#/pick:}" "$work.patch") || {
  echo "release.sh: the runner did not compose $new:" >&2
  echo "$ran" >&2
  exit 1
}
composed=$(sed -n 's/^tip \([0-9a-f]\{40\}\)$/\1/p' <<< "$ran")
[[ -n $composed ]] || { echo "release.sh: the runner named no tip: $ran" >&2; exit 1; }

# BUILT_AT, where its native wheels (plugin-NEW) were built at a commit of the same picks before this one existed:
# the composition is that commit's source but for what no native wheel is built from (`PURE`: the jax package's
# Python, the tests and the docs, which the release's own jax wheel and stage carry and test), and its message names
# it, or nothing of the release is pushed (the runner's own checkpoints, refs/heads/hooked/*, are its scratch); so the
# plugins are the release's native code, proven, never assumed (FarSilverfish, 2026-11-17: rebuilding at the
# release commit would cost three hours of capacity for the same .so files; 2026-11-18: post111's stage refused a
# test's skip and a Python capture fix on the built source, which no .so holds). A BUILT_AT that cannot be read or
# compared is refused, never passed (review).
PURE=(':(exclude,glob)jax/**/*.py' ':(exclude,glob)tests/**' ':(exclude,glob)docs/**')
if [[ -n ${BUILT_AT:-} ]]; then
  git -C "$checkout" fetch -q origin "$BUILT_AT" 2> /dev/null || true
  built=$(git -C "$checkout" rev-parse -q --verify "$BUILT_AT^{commit}") ||
    { echo "release.sh: BUILT_AT $BUILT_AT is no commit this checkout or origin holds" >&2; exit 1; }
  if ! git -C "$checkout" diff --quiet "$built" "$composed" -- . "${PURE[@]}"; then
    apart=$(git -C "$checkout" diff --name-only "$built" "$composed" -- . "${PURE[@]}" || true)
    echo "release.sh: $new's composition differs from BUILT_AT ${built:0:10} in what its native wheels are built from: ${apart:-unread}" >&2
    exit 1
  fi
  grep -Fq "${BUILT_AT:0:10}" <<< "$message" ||
    { echo "release.sh: the release message names no BUILT_AT ${BUILT_AT:0:10}" >&2; exit 1; }
fi

# The release branch alone, only where none is: the stack branch, where the line has one, moves once the stage has
# passed.
git -C "$work" push -q "--force-with-lease=refs/heads/release/$new:" origin "$composed:refs/heads/release/$new"

# A run that fails from here (no run found, a red stage) leaves the stack branch at the published release: the
# composition is kept by a tag, and its release branch removed, which the fork's hooks allow (a deletion), so
# NEW is composed again. A run whose end was not read leaves both as they are, its state said.
failed() {
  echo "release.sh: $1; $stays" >&2
  git -C "$work" push -q origin "$composed:refs/tags/failed/$new-${composed:0:10}" &&
    git -C "$work" push -q "--force-with-lease=refs/heads/release/$new:$composed" origin ":refs/heads/release/$new" &&
    echo "release.sh: $new's composition kept as failed/$new-${composed:0:10}, release/$new removed" >&2
  exit 1
}
token=release-$new-$(date +%s)-$$
# MACHINES, where set, the machines whose plugins it ships so far (patch-stack.yml's `machines`): the rest keep their
# earlier ones until the same release is published again with every machine.
gh workflow run patch-stack.yml -R AshishKumar4/jax --ref dew -f "publish=$release" -f "token=$token" \
  -f "from=release/$new" ${upstream:+-f "base=$upstream"} ${MACHINES:+-f "machines=$MACHINES"}
run=
for _ in $(seq 60); do
  run=$(gh run list -R AshishKumar4/jax --workflow patch-stack.yml -L 20 --json databaseId,displayTitle \
    --jq ".[] | select(.displayTitle == \"patch stack $token\") | .databaseId")
  [[ -n $run ]] && break
  sleep 5
done
[[ -n $run ]] || failed "no run of patch-stack.yml named $token in 5 minutes"
gh run watch "$run" -R AshishKumar4/jax > /dev/null || true
unread() {
  echo "release.sh: $1; release/$new is at $composed, left as it is; $stays" >&2
  exit 1
}
ended=$(gh run view "$run" -R AshishKumar4/jax --json status,conclusion --jq '.status + " " + .conclusion') ||
  unread "run $run's end could not be read"
# Ended, and how: a run still going (a watch that stopped early) or a conclusion not known here touches nothing.
case $ended in
  "completed success") ;;
  "completed failure" | "completed cancelled" | "completed timed_out" | "completed action_required" | \
    "completed neutral" | "completed skipped" | "completed stale" | "completed startup_failure")
    # A run that staged its wheels before it ended (jax-NEW holds them, which are never replaced) is resumed, not
    # composed again: its release branch stays for its jobs run again (review, 2026-11-17).
    # Absent only where GitHub says so (404): a lookup that failed otherwise touches nothing (review).
    if looked=$(gh api "repos/AshishKumar4/jax/releases/tags/jax-$new" --silent 2>&1); then
      unread "run $run ended ${ended#completed } after staging jax-$new: run its failed jobs again (gh run rerun $run --failed)${stack:+, then push $composed to $stack}"
    fi
    [[ $looked == *"HTTP 404"* ]] || unread "run $run ended ${ended#completed }, and whether jax-$new is staged could not be read ($looked)"
    failed "run $run ended ${ended#completed }" ;;
  *) unread "run $run has not ended as known ($ended)" ;;
esac
# Staged: the stack branch, where the line has one, forward to it, a fast-forward from the published release it was
# checked at.
[[ -z $stack ]] || git -C "$work" push -q origin "$composed:refs/heads/$stack"
echo "$new published from $composed (run $run)"
