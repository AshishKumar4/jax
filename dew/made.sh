#!/usr/bin/env bash
# made.sh DIRECTORY ARTIFACT=JOB...: each ARTIFACT of this workflow run, in DIRECTORY/ARTIFACT, as soon as its JOB has
# uploaded it; red where JOB ended without it.
# A job that `needs` JOB starts only once it has ended, whatever it does after that upload, and then waits for one of the
# forty runners the account's repositories share. Of post57's 24 minutes on aarch64 (run 52609876798), 129 s went by before
# a cell was asked for, and up to 161 between a wheel's upload and the job that attached it.
set -euo pipefail
into=$1 run=repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID; shift
for each in "$@"; do
  name=${each%%=*} job=${each#*=}
  while :; do
    # Whether the job has ended is read first: what it uploaded before that is then in the list.
    ended=$(gh api --paginate "$run/attempts/$GITHUB_RUN_ATTEMPT/jobs?per_page=100" \
      --jq ".jobs[] | select(.name == \"$job\") | .conclusion // empty")
    [[ -z $(gh api "$run/artifacts?name=$name" --jq '.artifacts[].id') ]] || break
    [[ -z $ended ]] || { echo "$job ended ($ended) without $name" >&2; exit 1; }
    # GitHub answers a repository's workflows a thousand calls an hour between them, and a cold build takes hours.
    sleep $((8 + SECONDS / 30))
  done
  gh run download "$GITHUB_RUN_ID" -R "$GITHUB_REPOSITORY" -n "$name" -D "$into/$name"
done
