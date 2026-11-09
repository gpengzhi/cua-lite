#!/usr/bin/env bash
# Fix three problems of the official map image (am1n3e/webarena-verified-map) in a running
# container. Idempotent; on success it marks the container fixed ($FIXED_MARK), and
# install.sh runs it on a map container until that mark exists.
# Adapted from xiongtao3's fix_map_site.sh.
#
# 1. `webarena-verified env start` readiness times out after 181 s.
#    supervisord starts with -c /etc/supervisor/conf.d/supervisord.conf, which has no
#    [unix_http_server], so the control socket is never created, while env-ctrl /status
#    polls `test -S /run/supervisord.sock` and waits 180 s per probe.
#    -> Add the socket config (bare supervisorctl reaches it through a symlink) and
#       restart this container only.
# 2. Tiles always 404.
#    mod_tile waits 30 s for an unrendered tile (ModTileMissingRequestTimeout 30), and a
#    cold z12 render takes about 57 s. The tile cache also sits in the writable layer
#    (lost with the container) while the wav_map_tiles volume (/data/tiles) stays empty.
#    -> Allow 120 s, move the cache onto /data/tiles, prewarm the health-check tile.
# 3. Geocoding and routing all fail (HAR status -1).
#    The client engine URLs (NOMINATIM_URL / FOSSGIS_OSRM_URL) are compiled into the JS.
#    The Dockerfile patched the plain .js to relative paths but not the precompressed
#    copies: a browser sending Accept-Encoding: br/gzip gets .js.br / .js.gz, which still
#    point at http://localhost:8080/, where nothing listens on the host. (Grepping the
#    plain .js makes it look fixed.)
#    -> Delete every precompressed copy (Apache compresses the plain files on the fly)
#       and make any absolute URL left in the plain files relative.
#
# Usage: bash fix_map_site.sh     (MAP_CONTAINER overrides the container [wav_map],
#                                  FIXED_MARK the mark [/etc/cua-lite-map-fixed])
set -euo pipefail

C="${MAP_CONTAINER:-wav_map}"
FIXED_MARK="${FIXED_MARK:-/etc/cua-lite-map-fixed}"

[[ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" == "true" ]] \
  || { echo "!! container $C is not running; start it first (install.sh up map)" >&2; exit 1; }

echo "== [1/4] $C: supervisord socket / tile timeout / tile cache on the volume / assets"
docker exec "$C" sh -ce '
  # supervisord control socket at the /run/supervisord.sock env-ctrl expects
  conf=/etc/supervisor/conf.d/supervisord.conf
  grep -q "^\[unix_http_server\]" "$conf" || cat >> "$conf" <<EOF

[unix_http_server]
file=/run/supervisord.sock
chmod=0700
EOF
  # supervisorctl XML-RPC entry (without it supervisorctl does not know its commands)
  grep -q "^\[rpcinterface:supervisor\]" "$conf" || cat >> "$conf" <<EOF

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface
EOF
  # Bare supervisorctl reads /etc/supervisor/supervisord.conf: point it at the same socket,
  # and keep the default file name reachable through a symlink after restarts.
  if [ -f /etc/supervisor/supervisord.conf ]; then
    sed -i "s|^file=.*|file=/run/supervisord.sock|" /etc/supervisor/supervisord.conf
    sed -i "s|^serverurl=.*|serverurl=unix:///run/supervisord.sock|" /etc/supervisor/supervisord.conf
  fi
  ln -sfn /run/supervisord.sock /run/supervisor.sock

  # Tiles: a cold render (~57 s) outlasts the 30 s wait -> 404
  sed -i "s/ModTileMissingRequestTimeout .*/ModTileMissingRequestTimeout 120/" \
    /etc/apache2/sites-enabled/tile-server.conf

  # Tile cache onto the /data/tiles volume (prewarmed tiles survive a new container); a
  # reused volume keeps its own tiles, and moving onto them would nest the directory.
  if [ ! -L /var/cache/renderd/tiles ]; then
    if [ -e /var/cache/renderd/tiles/default ] && [ ! -e /data/tiles/default ]; then
      mv /var/cache/renderd/tiles/default /data/tiles/default
    fi
    rm -rf /var/cache/renderd/tiles
    ln -s /data/tiles /var/cache/renderd/tiles
  fi

  # Client engine URLs: serve the plain files (Apache mod_deflate compresses them on the
  # fly) and make the absolute URLs left in them relative.
  rm -f /app/public/assets/*.br /app/public/assets/*.gz
  sed -i "s|http://localhost:8080/|/|g" /app/public/assets/*.js /app/public/assets/*.css 2>/dev/null || true
'

echo "== [2/4] docker restart $C (this container only)"
docker restart "$C" >/dev/null

echo "== [3/4] waiting for the supervisord services"
ok=""
for _ in $(seq 1 60); do
  # supervisorctl status exits 3 while a process is EXITED: collect the output first
  st="$(docker exec "$C" supervisorctl status 2>/dev/null || true)"
  if grep -q "renderd *RUNNING" <<<"$st"; then ok=1; break; fi
  sleep 2
done
[[ -n "$ok" ]] || { echo "!! timed out; supervisorctl status:" >&2; docker exec "$C" supervisorctl status 2>&1 || true; exit 1; }
docker exec "$C" supervisorctl status 2>&1 || true   # env-ctrl-init EXITED is expected (one-shot init)

echo "== [4/4] prewarming the health-check tile (a cold render takes about a minute), env-ctrl /status"
# Apache is a separate supervisord program and can come up after renderd: retry refusals.
docker exec "$C" curl -sf --noproxy "*" --retry 20 --retry-connrefused --retry-delay 3 \
  --max-time 180 -o /dev/null http://localhost:8080/tile/12/1205/1539.png
echo "tile ready"
# Informational: a slow or long /status must not fail the fix.
docker exec "$C" sh -c 'curl -s --noproxy "*" --max-time 20 http://localhost:8877/status' | head -c 600 || true
echo
docker exec "$C" touch "$FIXED_MARK"
echo "done: map container $C fixed"
