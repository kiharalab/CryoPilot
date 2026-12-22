#!/bin/bash
# Tests that the packaged program reaches the real sites with its own certificates.
# It deletes the system's certificates first, so it refuses to run outside a
# throwaway container. E2E_FROM must be published, and E2E_OLD must be online.
#     docker run --rm --platform linux/amd64 -v "$PWD:/t:ro" -v "$REPO/packaging:/e:ro" cryopilot-build bash /e/test_update_tls.sh
# Expected: the first line names the latest version, and the second part downloads
# a small real file, which then fails with "did not start" because it is not a program.
[ -f /.dockerenv ] || { echo "This deletes the system's certificates. Run it only in a throwaway container." >&2; exit 2; }
OLD=${E2E_OLD:-0.3.4}; FROM=${E2E_FROM:-0.3.5}
export HOME=/tmp/home LANG=C.UTF-8 PATH=/usr/bin:/bin CRYOPILOT_NO_ANALYTICS=1; mkdir -p $HOME/share /tmp/site
URL=https://kiharalab.org/CryoPilot/app/v$(echo $OLD | tr . _)/cryopilot-$OLD-linux-x86_64.sha256
SHA=$(curl -fsS $URL | sha256sum | cut -d' ' -f1); SIZE=$(curl -fsS $URL | wc -c)
rm -rf /etc/pki/tls/certs /etc/pki/ca-trust/extracted /etc/ssl/certs
cp /t/cryopilot-$FROM-linux-x86_64 $HOME/share/cryopilot-linux-x86_64; P=$HOME/share/cryopilot-linux-x86_64
echo "--- the real website"; $P update --check 2>&1 | tail -1
cat > /tmp/site/releases.json <<JSON
{"latest": {"version": "99.0.0", "date": "2026-11-20", "url": "$URL", "sha256": "$SHA", "size": $SIZE, "unpacked_mb": 1}, "releases": []}
JSON
/opt/build/bin/python -I -m http.server 18815 --bind 127.0.0.1 --directory /tmp/site >/dev/null 2>&1 & sleep 2
echo "--- kiharalab.org"; CRYOPILOT_RELEASES_URL=http://127.0.0.1:18815/releases.json $P update --yes 2>&1 | tail -2
