#!/usr/bin/env bash
# Bring up the WebArena-Verified sites this env drives. They run outside CUA-Lite
# (family REMOTE), in containers this script owns: named wav_<site>, labelled
# cua-lite.webarena_verified=1, published on 127.0.0.1 only. Containers and volumes
# without that label are never touched; the names also differ from the official CLI's
# webarena_verified_<site>, which `webarena-verified env start` deletes and recreates.
#
# Usage:
#   bash lite/gym/envs/webarena_verified/scripts/install.sh            # load + volumes + up
#   bash lite/gym/envs/webarena_verified/scripts/install.sh <command> [site...]
#     load      docker load each image from $WAV_DATA/docker/<image>.tar if there, else pull it
#     volumes   create the map's 9 volumes and fill 6 of them from $WAV_DATA/data (~190 GB;
#               extraction runs in detached containers, so rerunning keeps waiting)
#     up        start the sites (default: all) and wait until each answers
#     recreate  fresh containers, i.e. clean site data (default: the 4 writable sites)
#     down      remove the containers (default: all); images and volumes stay
#     status    container state and HTTP status of each site
# Sites: shopping shopping_admin reddit gitlab wikipedia map. Safe to rerun.
#
# Env:
#   WAV_SITE_CONFIG  the WebArena-Verified config.json the env uses (site ports come from
#                    its URLs; env-ctrl listens on site port + 1) [<env>/.cache/site_config.json]
#   WAV_DATA         directory with data/ (wikipedia_en_all_maxi_2022-05.zim, and the map's
#                    osm_tile_server.tar, nominatim_volumes.tar, osrm_routing.tar) and,
#                    optionally, docker/<image>.tar saved images (/ and : in the name -> _)
#
# Beyond `docker run` of the official images:
#   - wikipedia: am1n3e/webarena-verified-wikipedia is arm64-only; it wraps kiwix-serve 3.3.0,
#     which serves the same zim with its --customIndex landing page (wikipedia_index.html)
#   - gitlab: nginx listens on the external URL's port, so that port is published as is
#   - map: the volumes are filled with the map image's own tar (numeric owners, as the
#     official CLI's alpine tar keeps them), which marks each filled volume with a
#     .cua-lite-filled file; fix_map_site.sh runs on a map container until it marks the
#     container fixed (supervisord socket, tile timeout, precompressed assets)
#   - readiness probes send Host: localhost, since Magento redirects any other host
set -euo pipefail

die() { echo "install.sh: $*" >&2; exit 1; }

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
ENV_DIR=$(dirname "$SCRIPTS")
SITE_CONFIG=${WAV_SITE_CONFIG:-$ENV_DIR/.cache/site_config.json}
WAV_DATA=${WAV_DATA:-}
if [ -n "$WAV_DATA" ]; then  # docker -v takes absolute host paths only
    WAV_DATA=$(cd "$WAV_DATA" && pwd) || die "WAV_DATA is not a directory: $WAV_DATA"
fi
LABEL=cua-lite.webarena_verified
FILLED_MARK=.cua-lite-filled   # in a map volume: its tar extracted completely
FIXED_MARK=/etc/cua-lite-map-fixed  # in the map container: fix_map_site.sh completed
ALL="shopping shopping_admin reddit gitlab wikipedia map"
WRITABLE="shopping shopping_admin reddit gitlab"
ZIM=wikipedia_en_all_maxi_2022-05.zim

# The official CLI's map volumes (webarena_verified/environments/container/config.py),
# prefixed wav_map_: name, mount path, then for the 6 filled from a tar: tar, path, strip.
MAP_VOLUMES="
tile_db /data/database osm_tile_server.tar projects/ogma3/docker/volumes/osm-data/_data 6
routing_car /data/routing/car osrm_routing.tar car 1
routing_bike /data/routing/bike osrm_routing.tar bike 1
routing_foot /data/routing/foot osrm_routing.tar foot 1
nominatim_db /data/nominatim/postgres nominatim_volumes.tar projects/metis2/docker/docker/volumes/nominatim-data/_data 7
nominatim_flatnode /data/nominatim/flatnode nominatim_volumes.tar projects/metis2/docker/docker/volumes/nominatim-flatnode/_data 7
website_db /var/lib/postgresql/14/main
tiles /data/tiles
style /data/style"

check_site() {
    case " $ALL " in *" $1 "*) ;; *) die "unknown site: $1 (sites: $ALL)" ;; esac
}

image() {
    case $1 in
        wikipedia) echo ghcr.io/kiwix/kiwix-serve:3.3.0 ;;
        *) echo "am1n3e/webarena-verified-$1:latest" ;;
    esac
}

# The site's port from its URL in the site config; the URL must point at this host.
port() {
    [ -f "$SITE_CONFIG" ] || die "site config not found: $SITE_CONFIG (set WAV_SITE_CONFIG)"
    python3 -I - "$SITE_CONFIG" "$1" <<'EOF'
import json, sys
from urllib.parse import urlsplit
path, site = sys.argv[1:]
env = json.load(open(path))["environments"].get(f"__{site.upper()}__")
if not env:
    sys.exit(f"install.sh: no __{site.upper()}__ in {path}")
url = urlsplit(env["urls"][env.get("active_url_idx") or 0])
if url.hostname not in ("localhost", "127.0.0.1"):
    sys.exit(f"install.sh: {site} URL {url.geturl()} is not on this host")
print(url.port or 80)
EOF
}

# A page that answers 200 once the site is up (/admin also proves the admin base URL;
# reddit's /login redirects a client without cookies).
ready_path() {
    case $1 in
        shopping) echo /customer/account/login ;;
        shopping_admin) echo /admin ;;
        gitlab) echo /users/sign_in ;;
        *) echo / ;;
    esac
}

ready_timeout() {
    case $1 in
        gitlab) echo 1200 ;;
        map) echo 900 ;;
        *) echo 600 ;;
    esac
}

exists() { docker container inspect "$1" >/dev/null 2>&1; }

owned() {
    [ "$(docker container inspect -f "{{index .Config.Labels \"$LABEL\"}}" "$1" 2>/dev/null)" = 1 ]
}

running() { [ "$(docker container inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }

http_code() {  # <port> <site>
    curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 10 \
        "http://localhost:$1$(ready_path "$2")" || true
}

wait_ready() {
    local site=$1 p limit start=$SECONDS next=60 code
    p=$(port "$site")
    limit=$(ready_timeout "$site")
    while :; do
        code=$(http_code "$p" "$site")
        if [ "$code" = 200 ]; then
            echo "$site: ready on http://localhost:$p after $((SECONDS - start)) s"
            return
        fi
        if ! running "wav_$site"; then
            docker logs --tail 20 "wav_$site" >&2 || true
            die "wav_$site is not running"
        fi
        [ $((SECONDS - start)) -lt "$limit" ] || die "$site: no HTTP 200 after $limit s (last: $code)"
        if [ $((SECONDS - start)) -ge "$next" ]; then
            echo "$site: waiting, HTTP $code after $((SECONDS - start)) s"
            next=$((next + 60))
        fi
        sleep 5
    done
}

need_data() {
    [ -n "$WAV_DATA" ] || die "set WAV_DATA to the directory holding data/ (see the header)"
    [ -e "$WAV_DATA/data/$1" ] || die "missing $WAV_DATA/data/$1"
}

load_image() {
    local img=$1 tar
    if docker image inspect "$img" >/dev/null 2>&1; then
        echo "$img: present"
        return
    fi
    tar=${WAV_DATA:+$WAV_DATA/docker/$(tr '/:' '__' <<<"$img").tar}
    if [ -n "$tar" ] && [ -e "$tar" ]; then
        head -c 1 "$tar" >/dev/null 2>&1 || die "$(id -un) cannot read $tar"
        echo "$img: loading $tar"
        docker load -i "$tar" | tail -1
    else
        echo "$img: pulling"
        docker pull "$img"
    fi
    docker image inspect "$img" >/dev/null 2>&1 || die "$img is still missing"
}

# The mark sits in the volume itself: any user of this Docker daemon sees it, and a
# volume removed and created again (empty) has none. Checked without creating the volume.
filled() {
    docker volume inspect "$1" >/dev/null 2>&1 \
        && docker run --rm --entrypoint test -v "$1:/vol:ro" "$(image map)" -e "/vol/$FILLED_MARK"
}

map_volumes_filled() {
    local name tarf
    while read -r name _ tarf _; do
        [ -n "$tarf" ] || continue
        filled "wav_map_$name" || die "wav_map_$name is not filled: run 'install.sh volumes'"
    done <<<"$MAP_VOLUMES"
}

run_site() {
    local site=$1 p name mount
    docker image inspect "$(image "$site")" >/dev/null 2>&1 || die "no $(image "$site"): run 'install.sh load'"
    p=$(port "$site")
    local args=(-d --name "wav_$site" --label "$LABEL=1")
    case $site in
        wikipedia)
            need_data "$ZIM"
            args+=(-p "127.0.0.1:$p:80" -v "$WAV_DATA/data:/data:ro"
                -v "$SCRIPTS/wikipedia_index.html:/srv/index.html:ro"
                "$(image wikipedia)" --customIndex=/srv/index.html "$ZIM")
            ;;
        gitlab)
            args+=(-p "127.0.0.1:$p:$p" -p "127.0.0.1:$((p + 1)):8877"
                -e "WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:$p" "$(image gitlab)")
            ;;
        map)
            map_volumes_filled
            while read -r name mount _; do
                [ -n "$name" ] && args+=(-v "wav_map_$name:$mount")
            done <<<"$MAP_VOLUMES"
            args+=(-p "127.0.0.1:$p:8080" -p "127.0.0.1:$((p + 1)):8877"
                -e "WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:$p" "$(image map)")
            ;;
        *)
            args+=(-p "127.0.0.1:$p:80" -p "127.0.0.1:$((p + 1)):8877"
                -e "WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:$p" "$(image "$site")")
            ;;
    esac
    docker run "${args[@]}" >/dev/null
    echo "$site: started wav_$site"
}

# Start (or create) the given sites, then wait for each; once the map website answers,
# fix_map_site.sh runs unless the container is marked fixed (a failed fix reruns).
start_sites() {
    local site
    for site in "$@"; do
        if exists "wav_$site"; then
            owned "wav_$site" || die "wav_$site exists but is not this script's; leaving it alone"
            running "wav_$site" || { docker start "wav_$site" >/dev/null; echo "$site: restarted"; }
        else
            run_site "$site"
        fi
    done
    for site in "$@"; do
        wait_ready "$site"
        if [ "$site" = map ] && ! docker exec wav_map test -e "$FIXED_MARK"; then
            MAP_CONTAINER=wav_map FIXED_MARK=$FIXED_MARK bash "$SCRIPTS/fix_map_site.sh"
            wait_ready map
        fi
    done
}

remove_sites() {
    local site
    for site in "$@"; do
        exists "wav_$site" || continue
        owned "wav_$site" || die "wav_$site exists but is not this script's; leaving it alone"
        docker rm -f -v "wav_$site" >/dev/null
        echo "$site: removed wav_$site"
    done
}

cmd_load() {
    local site
    for site in "$@"; do
        load_image "$(image "$site")"
    done
}

cmd_volumes() {
    local name mount tarf path strip vol job code helper filling jobs=()
    # The map image's GNU tar extracts the data. --numeric-owner keeps the archive's ids
    # (as the official CLI's alpine tar does): the tar names postgres' uid 101
    # systemd-resolve, which is uid 102 in this image.
    helper=$(image map)
    docker image inspect "$helper" >/dev/null 2>&1 || die "no $helper: run 'install.sh load map'"
    while read -r name mount tarf path strip; do
        [ -n "$name" ] || continue
        vol=wav_map_$name
        if ! docker volume inspect "$vol" >/dev/null 2>&1; then
            docker volume create --label "$LABEL=1" "$vol" >/dev/null
        elif [ "$(docker volume inspect -f "{{index .Labels \"$LABEL\"}}" "$vol")" != 1 ]; then
            die "volume $vol exists but is not this script's"
        fi
        [ -n "$tarf" ] || continue  # left empty: the map image fills it on first start
        job=wav_fill_$name
        if filled "$vol"; then
            # a fill that finished while this script was not waiting leaves its container
            if exists "$job" && ! running "$job"; then docker rm "$job" >/dev/null; fi
            echo "$vol: filled"
            continue
        fi
        if exists "$job"; then
            echo "$vol: still filling"
        else
            need_data "$tarf"
            [ -z "$(docker run --rm --entrypoint ls -v "$vol:/vol:ro" "$helper" -A /vol)" ] \
                || die "$vol has data but no $FILLED_MARK (an interrupted fill?): docker volume rm $vol, then rerun"
            # shellcheck disable=SC2016  # expanded by the container's sh
            docker run -d --name "$job" --label "$LABEL=1" --entrypoint sh \
                -v "$WAV_DATA/data:/tar:ro" -v "$vol:/vol" "$helper" -c \
                'tar -xf "/tar/$0" --numeric-owner --strip-components="$1" -C /vol "$2" && touch "/vol/$3"' \
                "$tarf" "$strip" "$path" "$FILLED_MARK" >/dev/null
            echo "$vol: filling from $tarf"
        fi
        jobs+=("$job:$vol")
    done <<<"$MAP_VOLUMES"
    while filling=$(docker ps --filter "label=$LABEL=1" --filter name=^wav_fill_ --format '{{.Names}}'); [ -n "$filling" ]; do
        echo "$(date '+%F %T') still filling: $(sed 's/^wav_fill_//' <<<"$filling" | tr '\n' ' ')"
        sleep "${WAV_POLL:-60}"
    done
    for job in "${jobs[@]}"; do
        vol=${job#*:}
        job=${job%%:*}
        code=$(docker wait "$job")
        if [ "$code" != 0 ]; then
            docker logs --tail 20 "$job" >&2 || true
            docker rm "$job" >/dev/null
            die "$vol: tar exited $code; docker volume rm $vol, then rerun"
        fi
        docker rm "$job" >/dev/null
        echo "$vol: filled"
    done
}

cmd_status() {
    local site state p
    printf '%-15s %-10s %-5s %s\n' SITE CONTAINER HTTP URL
    for site in "$@"; do
        p=$(port "$site")
        state=$(docker container inspect -f '{{.State.Status}}' "wav_$site" 2>/dev/null || echo absent)
        printf '%-15s %-10s %-5s %s\n' "$site" "$state" "$(http_code "$p" "$site")" \
            "http://localhost:$p$(ready_path "$site")"
    done
}

cmd=${1:-all}
shift || true
for site in "$@"; do check_site "$site"; done
# No site given: all of them, or for recreate the writable ones.
if [ $# -eq 0 ]; then
    # shellcheck disable=SC2086  # word lists
    if [ "$cmd" = recreate ]; then set -- $WRITABLE; else set -- $ALL; fi
fi
case $cmd in
    all)
        cmd_load "$@"
        case " $* " in *" map "*) cmd_volumes ;; esac
        start_sites "$@"
        ;;
    load) cmd_load "$@" ;;
    volumes) cmd_volumes ;;
    up) start_sites "$@" ;;
    recreate)
        remove_sites "$@"
        start_sites "$@"
        ;;
    down) remove_sites "$@" ;;
    status) cmd_status "$@" ;;
    *) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0" >&2; exit 2 ;;
esac
