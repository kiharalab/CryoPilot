#!/bin/bash
# Tests updating between two real builds, as a new user with a clean home. It
# starts from a real old version, upgrades with the installer, updates from the
# app and with cryopilot update, makes updates fail, and checks what stays.
#
# E2E_FROM must be the installer's LATEST. Build E2E_TO, a throwaway version, from
# the same source, without changing app/version.py:
#     CRYOPILOT_BUILD_AS_VERSION=0.3.6 packaging/build_linux.sh
# E2E_BIN holds both binaries, their .sha256 files, and install.sh. It uses ports
# 18813 and 18814. It leaves the install count alone, and exits with the number of
# failures. Docker on a Mac, from a folder with those files:
#     docker run --rm --platform linux/amd64 -v "$PWD:/t:ro" -v "$REPO/packaging:/e:ro" cryopilot-build \
#         bash -c 'useradd -m tester; chmod 1777 /tmp; runuser -u tester -- env -i bash /e/test_update.sh'
# On a Linux computer, with a test folder on the disk you want to test:
#     env -i E2E_ROOT=$PWD/run E2E_BIN=$PWD/bin E2E_PY=/usr/bin/python3 bash test_update.sh
set -u
ROOT=${E2E_ROOT:-/tmp}; BIN=${E2E_BIN:-/t}
OLD=${E2E_OLD:-0.3.4}; FROM=${E2E_FROM:-0.3.5}; TO=${E2E_TO:-0.3.6}
export HOME=$ROOT/home LANG=C.UTF-8 PATH=/usr/bin:/bin SHELL=/bin/bash
export CRYOPILOT_NO_ANALYTICS=1
mkdir -p "$HOME"; cd "$HOME"
PY=${E2E_PY:-/opt/build/bin/python}; SITE=$ROOT/site; P=18813; A=18814
SHARE=$HOME/.local/share/cryopilot; CACHE=$HOME/.cache/cryopilot
FAILED=0
ok() { echo "PASS  $1"; }
no() { echo "FAIL  $1 ${2:-}"; FAILED=$((FAILED+1)); }
is() { if [ "$2" = "$3" ]; then ok "$1"; else no "$1" "(got: $2 / wanted: $3)"; fi; }
has() { case "$2" in *"$3"*) ok "$1";; *) no "$1" "(got: $2)";; esac; }
exists() { if ls -d $2 >/dev/null 2>&1; then ok "$1"; else no "$1" "($2 is missing)"; fi; }
gone() { if ls -d $2 >/dev/null 2>&1; then no "$1" "($2 still there)"; else ok "$1"; fi; }
head1() { echo; echo "=== $1"; }
wait_for() { for _ in $(seq 1 "$2"); do eval "$1" && return 0; sleep 1; done; return 1; }
files() { ls -A "$SHARE" | tr '\n' ' ' | sed 's/ $//'; }
disk() { du -sh "$SHARE" "$CACHE" 2>/dev/null | awk '{print $1, $2}' | sed "s#$HOME#~#"; }

mkdir -p $SITE
for v in $FROM $TO; do
  d=$SITE/CryoPilot/app/v$(echo $v | tr . _); mkdir -p $d
  ln -s $BIN/cryopilot-$v-linux-x86_64 $d/; ln -s $BIN/cryopilot-$v-linux-x86_64.sha256 $d/
done
publish() { # publish VERSION FILE SHA
  $PY -I - "$1" "$2" "$3" "$SITE" "$FROM" <<'PYEOF'
import hashlib, json, os, sys
version, path, sha, site, previous = sys.argv[1:6]
digest = hashlib.sha256(open(path, "rb").read()).hexdigest() if sha == "-" else sha
url = f"http://127.0.0.1:18813/{os.path.relpath(path, site)}"
json.dump({"latest": {"version": version, "date": "2026-11-20", "url": url, "sha256": digest, "size": os.path.getsize(path), "unpacked_mb": 900},
           "releases": [{"version": version, "date": "2026-11-20", "notes": ["The test release."]}, {"version": previous, "date": "2026-11-04", "notes": ["Updates."]}]}, open(f"{site}/releases.json", "w"))
PYEOF
}
GOOD=$SITE/CryoPilot/app/v$(echo $TO | tr . _)/cryopilot-$TO-linux-x86_64
publish $TO "$GOOD" -
$PY -I -m http.server $P --bind 127.0.0.1 --directory $SITE >$ROOT/site.log 2>&1 &
SITE_PID=$!
trap 'kill $SITE_PID 2>/dev/null' EXIT
sed "s#^DOWNLOADS=.*#DOWNLOADS=http://127.0.0.1:$P/CryoPilot/app#" $BIN/install.sh > $ROOT/install_test.sh
wait_for "curl -fs http://127.0.0.1:$P/releases.json -o /dev/null" 20 || no "the test site starts"
export CRYOPILOT_RELEASES_URL=http://127.0.0.1:$P/releases.json

head1 "A person on $OLD, with the layout the installer made before $FROM"
mkdir -p "$SHARE" "$HOME/.local/bin"
curl -fsSL -o "$SHARE/cryopilot-$OLD-linux-x86_64" "https://kiharalab.org/CryoPilot/app/v$(echo $OLD | tr . _)/cryopilot-$OLD-linux-x86_64"
chmod 755 "$SHARE/cryopilot-$OLD-linux-x86_64"
ln -s "$SHARE/cryopilot-$OLD-linux-x86_64" "$HOME/.local/bin/cryopilot"
printf '# my settings
export PATH="%s:$PATH"  # added by the CryoPilot installer
' "$HOME/.local/bin" > "$HOME/.bashrc"
export PATH=$HOME/.local/bin:$PATH
is "$OLD installed" "$(cryopilot --version 2>/dev/null)" "cryopilot $OLD"
exists "$OLD is unpacked" "$CACHE/$OLD-*"
is "old layout keeps a versioned program" "$(files)" "cryopilot-$OLD-linux-x86_64"
# Data that an update must never touch.
mkdir -p "$HOME/.cryopilot/app/projects/keep"; echo projects > "$HOME/.cryopilot/app/projects/keep/data"; echo sessions > "$HOME/.cryopilot/keep.sqlite3"
keep_hash() { cat "$HOME/.bashrc" "$HOME/.cryopilot/app/projects/keep/data" "$HOME/.cryopilot/keep.sqlite3" | sha256sum; }
KEEP=$(keep_hash)
disk

head1 "Upgrade from $OLD with the new installer"
env PATH=/usr/bin:/bin sh $ROOT/install_test.sh --yes > $ROOT/out.txt 2>&1; is "installer exits 0" "$?" 0
is "one program, no old copy, no temp folder" "$(files)" "cryopilot-linux-x86_64"
is "the command points to it" "$(readlink "$HOME/.local/bin/cryopilot")" "$SHARE/cryopilot-linux-x86_64"
is "$FROM runs" "$(cryopilot --version 2>/dev/null)" "cryopilot $FROM"
has "it mentions running servers" "$(cat $ROOT/out.txt)" "keeps the old version until you restart"
is "PATH line not added twice" "$(grep -c 'added by the CryoPilot installer' "$HOME/.bashrc")" 1
exists "$OLD folder stays for now: it has no marks, so another computer could use it" "$CACHE/$OLD-*"
cryopilot --remove-old-versions; exists "still there after a fresh check" "$CACHE/$OLD-*"
touch -d '8 days ago' "$CACHE"/$OLD-*/.complete
OUT=$(cryopilot --remove-old-versions); has "after a week it goes" "$OUT" "Removed the unpacked files of CryoPilot $OLD"
gone "$OLD folder removed" "$CACHE/$OLD-*"; exists "$FROM folder stays" "$CACHE/$FROM-*"
disk

head1 "Things in the cache that are not ours stay"
mkdir -p "$CACHE/mydata" "$CACHE/0.0.1-notahexbuild"; echo x > "$CACHE/notes.txt"; ln -s "$CACHE/mydata" "$CACHE/0.0.2-abcdefabcdef"
cryopilot --remove-old-versions >/dev/null
exists "other folder" "$CACHE/mydata"; exists "file" "$CACHE/notes.txt"; exists "lookalike" "$CACHE/0.0.1-notahexbuild"; exists "link" "$CACHE/0.0.2-abcdefabcdef"
rm -rf "$CACHE/mydata" "$CACHE/0.0.1-notahexbuild" "$CACHE/notes.txt" "$CACHE/0.0.2-abcdefabcdef"

head1 "Update from the app, with a server running"
export CRYOPILOT_TOKEN=test-token-for-the-update-check-1234
api() { curl -fs -m 10 -H "Authorization: Bearer $CRYOPILOT_TOKEN" "$@" "http://127.0.0.1:$A$ROUTE"; }
get() { ROUTE=$1 api; }
post() { ROUTE=$1 api -X POST -H 'Sec-Fetch-Site: same-origin'; }
field() { $PY -I -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1], {}, d))" "$1"; }
cryopilot --no-open --port $A > $ROOT/server.log 2>&1 &
SERVER=$!
wait_for "curl -fs -m 2 http://127.0.0.1:$A/api/auth/status -o /dev/null" 180 && ok "server $FROM answers" || no "server $FROM answers" "$(tail -5 $ROOT/server.log)"
wait_for '[ "$(get /api/update | field latest)" = $TO ]' 30 && ok "the server finds $TO on its own" || no "the server finds $TO"
is "the server says what is running" "$(get /api/update | field current)" $FROM
is "the setup reports the version" "$(get /api/setup | field version)" $FROM
has "only the new release counts as new" "$(get /api/update | field new_releases)" "The test release."
exists "the server marked its folder" "$CACHE/$FROM-*/.used-on-*"
post /api/update/restart >/dev/null; is "restart refused before an install" "$?" 22
post /api/update/install >/dev/null
wait_for '[ "$(get /api/update | field "install[\"state\"]")" = ready ]' 400 && ok "the update installs" || no "the update installs" "$(get /api/update | field install)"
is "the program is $TO now" "$(cryopilot --version 2>/dev/null)" "cryopilot $TO"
is "one program, nothing else" "$(files)" "cryopilot-linux-x86_64"
is "the server keeps running the old version" "$(get /api/update | field current)" $FROM
exists "its folder stays while it runs" "$CACHE/$FROM-*"; exists "the new folder is ready" "$CACHE/$TO-*/.complete"
post /api/update/restart >/dev/null; is "restart accepted" "$?" 0
wait_for '[ "$(get /api/update 2>/dev/null | field current 2>/dev/null)" = $TO ]' 180 && ok "back up on $TO, same token" || no "back up on $TO" "$(tail -8 $ROOT/server.log)"
if kill -0 $SERVER 2>/dev/null; then ok "same process ID"; else no "same process ID"; fi
running() { tr '\0' ' ' < /proc/$1/cmdline; }
has "the process runs from the new folder" "$(running $SERVER)" "/$TO-"
is "no notice any more" "$(get /api/update | field latest)" None
wait_for '! ls -d "$CACHE"/$FROM-* >/dev/null 2>&1' 30 && ok "the old folder is removed after the restart" || no "the old folder is removed after the restart"
kill -TERM $SERVER; wait $SERVER 2>/dev/null; is "the new server ends on SIGTERM as uvicorn does" "$?" 143; has "after a clean shutdown" "$(tail -3 $ROOT/server.log)" "Finished server process"
disk

head1 "cryopilot update with a background server running"
sh $ROOT/install_test.sh --yes >/dev/null 2>&1; is "back on $FROM" "$(cryopilot --version 2>/dev/null)" "cryopilot $FROM"
unset CRYOPILOT_TOKEN
echo 'a lab password 123' | cryopilot password >/dev/null
OUT=$(cryopilot start --port $A 2>&1); has "background server starts" "$OUT" "CryoPilot is running"
BG=$($PY -I -c "import json,os; print(json.load(open(os.path.expanduser('~/.cryopilot/app/server.pid')))['pid'])")
has "status tells about the update" "$(cryopilot status)" "CryoPilot $TO is available"
OUT=$(cryopilot update --check 2>&1); has "--check shows what changed" "$OUT" "The test release."; is "--check installs nothing" "$(cryopilot --version 2>/dev/null)" "cryopilot $FROM"
OUT=$(cryopilot update </dev/null 2>&1); is "no terminal and no --yes: it does not install" "$?" 2
OUT=$(cryopilot update --yes 2>&1); is "update exits 0" "$?" 0; echo "$OUT" | sed 's/^/      | /'
is "the program is $TO" "$(cryopilot --version 2>/dev/null)" "cryopilot $TO"
is "one program, nothing else" "$(files)" "cryopilot-linux-x86_64"
has "the running server still runs $FROM" "$(running $BG)" "/$FROM-"
exists "its folder is not removed under it" "$CACHE/$FROM-*"
is "and it still answers" "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$A/api/auth/status)" 200
OUT=$(cryopilot restart --port $A 2>&1); has "restart works" "$OUT" "CryoPilot is running"
BG=$($PY -I -c "import json,os; print(json.load(open(os.path.expanduser('~/.cryopilot/app/server.pid')))['pid'])")
has "now it runs $TO" "$(running $BG)" "/$TO-"
wait_for '! ls -d "$CACHE"/$FROM-* >/dev/null 2>&1' 30 && ok "the old folder goes after the restart" || no "the old folder goes after the restart"
has "stop works" "$(cryopilot stop 2>&1)" "CryoPilot stopped"
OUT=$(cryopilot update --check 2>&1); has "says it is the latest" "$OUT" "is the latest version"
disk

head1 "Another computer that shares the home folder"
sh $ROOT/install_test.sh --yes >/dev/null 2>&1; cryopilot --version >/dev/null 2>&1
mkdir -p "$CACHE/0.3.1-111111111111"; touch "$CACHE/0.3.1-111111111111/.complete" "$CACHE/0.3.1-111111111111/.used-on-dove"
cryopilot --remove-old-versions >/dev/null; exists "a recent mark from dove keeps the folder" "$CACHE/0.3.1-111111111111"
touch -d '31 minutes ago' "$CACHE/0.3.1-111111111111/.used-on-dove"
cryopilot --remove-old-versions >/dev/null; gone "an old mark does not" "$CACHE/0.3.1-111111111111"

head1 "Updates that fail change nothing"
before() { BEFORE=$(sha256sum "$SHARE/cryopilot-linux-x86_64"); FOLDERS=$(ls -A "$CACHE"); }
same() { is "$1: program unchanged" "$(sha256sum "$SHARE/cryopilot-linux-x86_64")" "$BEFORE"; is "$1: no leftovers" "$(files)" "cryopilot-linux-x86_64"; is "$1: same unpacked folders" "$(ls -A "$CACHE")" "$FOLDERS"; }
before
publish $TO "$GOOD" "$(printf 0%.0s $(seq 1 64))"
OUT=$(cryopilot update --yes 2>&1); is "wrong checksum fails" "$?" 1; has "and says so" "$OUT" "checksum"; same "wrong checksum"
head -c 2000000 "$GOOD" > $SITE/truncated; publish $TO $SITE/truncated -
OUT=$(cryopilot update --yes 2>&1); is "a cut-off program fails" "$?" 1; has "and says so" "$OUT" "did not start"; same "cut-off program"
printf '#!/bin/sh\necho "cryopilot 0.3.9"\n' > $SITE/wrong; publish $TO $SITE/wrong -
OUT=$(cryopilot update --yes 2>&1); is "a program with another version fails" "$?" 1; same "another version"
publish $TO "$GOOD" -; sed -i 's#http://127.0.0.1:18813/CryoPilot#http://127.0.0.1:18813/missing#' $SITE/releases.json
OUT=$(cryopilot update --yes 2>&1); is "a missing download fails" "$?" 1; has "and says so" "$OUT" "download failed"; same "missing download"
publish $TO "$GOOD" -
chmod 555 "$SHARE"; OUT=$(cryopilot update --yes 2>&1); is "a read-only folder fails" "$?" 1; has "and says so" "$OUT" "cannot write"; chmod 755 "$SHARE"; same "read-only folder"
touch "$SHARE/.cryopilot-update.part"; OUT=$(cryopilot update --yes 2>&1); is "a second update at the same time is refused" "$?" 1; has "and says so" "$OUT" "Another update is running"; rm -f "$SHARE/.cryopilot-update.part"

head1 "A copy downloaded by hand"
mkdir -p $ROOT/dl; cp "$SHARE/cryopilot-linux-x86_64" $ROOT/dl/cryopilot-$FROM-linux-x86_64
OUT=$($ROOT/dl/cryopilot-$FROM-linux-x86_64 update --yes 2>&1); is "it updates" "$?" 0
is "the new file has the new name, the old is gone" "$(ls -A $ROOT/dl)" "cryopilot-$TO-linux-x86_64"
is "it runs" "$($ROOT/dl/cryopilot-$TO-linux-x86_64 --version 2>/dev/null)" "cryopilot $TO"

head1 "Fresh install as a new user, with questions in a terminal"
export HOME=$ROOT/home2; mkdir -p "$HOME"; cd "$HOME"; SHARE=$HOME/.local/share/cryopilot; CACHE=$HOME/.cache/cryopilot
printf '\n\n\n\n\n\n' | script -qfc "sh $ROOT/install_test.sh" /dev/null > $ROOT/out.txt 2>&1
has "the summary names the program" "$(cat $ROOT/out.txt)" "cryopilot-linux-x86_64"
is "one program" "$(files)" "cryopilot-linux-x86_64"
is "it runs" "$("$HOME/.local/bin/cryopilot" --version 2>/dev/null)" "cryopilot $FROM"
printf "\n\n$ROOT/home2/othercache\n\n\n\n" | script -qfc "sh $ROOT/install_test.sh" /dev/null > $ROOT/out.txt 2>&1
has "another unpack folder writes a small script" "$(head -2 "$HOME/.local/bin/cryopilot")" "#!/bin/sh"
is "it unpacks there" "$("$HOME/.local/bin/cryopilot" --version 2>/dev/null)" "cryopilot $FROM"; exists "in that folder" "$ROOT/home2/othercache/$FROM-*"
OUT=$("$HOME/.local/bin/cryopilot" update --yes 2>&1); is "it updates through the script" "$?" 0
is "it stays in that folder" "$("$HOME/.local/bin/cryopilot" --version 2>/dev/null)" "cryopilot $TO"; exists "new version there too" "$ROOT/home2/othercache/$TO-*"
gone "not in the default cache" "$CACHE/$TO-*"

head1 "What must never change"
export HOME=$ROOT/home
is "projects, sessions, and the shell startup file" "$(keep_hash)" "$KEEP"
echo; echo "Failures: $FAILED"
exit $FAILED
