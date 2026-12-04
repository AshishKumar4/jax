#!/usr/bin/env bash
# Compose the next release on the dedicated CPU worker. One maintained family per
# ordinary commit (or its fixup); pre-commit runs in the source checkout. The
# result is a local release ref/bundle for the publishing controller, never a scratch push.
set -euo pipefail
checkout=$1 base=$2 new=$3 message=$4;shift 4
[[ $# -gt 0 && "$new" == "${base%.post*}.post$((${base##*.post}+1))" ]] || { echo 'not the next release or no family patches' >&2;exit 2; }
cd "$checkout"
git fetch -q origin "refs/heads/release/$base:refs/remotes/origin/release/$base"
published=$(git rev-parse "origin/release/$base");ref=refs/heads/release/$new
if git ls-remote --exit-code origin "$ref" | grep -q .;then echo "$ref already published" >&2;exit 1;fi
# A pre-existing branch of a higher post is not a licence to fork the release line.
mapfile -t released < <(git ls-remote --heads origin "refs/heads/release/${base%.post*}.post*")
for line in "${released[@]}"; do name=${line##*.post}; if [[ $name =~ ^[0-9]+$ ]] && (( name > ${base##*.post} ));then echo 'another post already superseded base' >&2;exit 1;fi; done
git switch --detach "$published"
hook=$(git rev-parse --git-path hooks/pre-commit);test -x "$hook" || { echo 'source pre-commit hook missing on worker' >&2;exit 1; }
for family in "$@";do
 subject=$(git show -s --format=%s "$family");[[ "$subject" =~ ^(fixup!\ )?\[stack\]\ [^:]+: ]] || { echo "not a maintained family: $family" >&2; exit 1; };
 git cherry-pick --no-commit "$family"
 git commit -C "$family"
done
python3 - "$base" "$new" <<'PY'
import pathlib,sys
p=pathlib.Path('jax/version.py');text=p.read_text();orig='_release_version: str | None = "'+sys.argv[1]+'"';assert text.count(orig)==1;p.write_text(text.replace(orig,'_release_version: str | None = "'+sys.argv[2]+'"'))
PY
git add -- jax/version.py
git commit -m "Release $new: $message"
git merge-base --is-ancestor "$published" HEAD
if [[ -n ${BUILT_AT:-} ]];then
    a=$(git rev-parse "$BUILT_AT^{commit}")
    git diff --quiet "$a" HEAD -- . ':(exclude,glob)jax/**/*.py' ':(exclude,glob)tests/**' ':(exclude,glob)docs/**'
fi
git update-ref "$ref" HEAD
printf 'CANDIDATE=%s\n' "$(git rev-parse HEAD)"
