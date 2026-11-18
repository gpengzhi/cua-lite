#!/bin/bash
# Set up webharbor.v1: the task catalog and the per-site images.
#
# Nothing is built here. Each episode runs two existing images (see ../container.py):
#   * the upstream per-site image wildawm/webharbor:<site>-v1 (`pull` below), and
#   * cua-lite/webharbor.webvoyager:latest as the browser sidecar
#     (lite/gym/envs/webharbor/webvoyager/scripts/install.sh builds or pulls it).
#
# Usage:
#   uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh tasks
#   uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh pull --subset test   # | --sites amazon,allrecipes | --all
#   uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh save DIR --subset test
#   uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh load DIR
#   uv run --no-sync bash lite/gym/envs/webharbor/v1/scripts/install.sh status
#
# Env:
#   WEBHARBOR_V1_REGISTRY_MIRROR  registry host proxying Docker Hub; `pull` fetches
#                                 <mirror>/wildawm/webharbor:<site>-v1 and keeps only the
#                                 canonical wildawm/webharbor:<site>-v1 tag. Unset = Docker Hub.
#   HF_ENDPOINT                   Hugging Face endpoint for `tasks` (huggingface_hub's own variable).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ENV_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_DIR="$ENV_DIR/.cache"
CATALOG="$CACHE_DIR/tasks.json"
TASKS_REPO="ChilleD/WebHarbor-Tasks"
TASKS_REVISION="3b1da40d1f52426706aab38ae7cbd1a6dc12e030"

log() { echo "[webharbor.v1 install] $*" >&2; }

image_exists() { docker image inspect "$1" >/dev/null 2>&1; }

source "$ENV_DIR/../../../scripts/image_build.sh"

require_catalog() {
    [ -f "$CATALOG" ] || { log "no catalog at $CATALOG; run: $0 tasks"; exit 1; }
}

tasks() {
    # The snapshot (~40k small files) is only an intermediate: the catalog and one
    # tests archive per site are what the env reads, so it never lands under lite/.
    # Build into temporary outputs and swap in only on success — a failed rebuild
    # must leave the previous .cache usable. The body runs in a subshell whose
    # EXIT trap removes the ~490 MB download: errexit skips RETURN traps, so a
    # RETURN trap cannot clean up a mid-function failure.
    (
        set -euo pipefail
        trap 'rm -rf "$download" "$tests_new"' EXIT
        local download tests_new
        download="$(mktemp -d)"
        tests_new="$CACHE_DIR/tests.new"
        rm -rf "$tests_new"
        log "downloading $TASKS_REPO@${TASKS_REVISION:0:8} into $download ..."
        python - "$TASKS_REPO" "$TASKS_REVISION" "$download" <<'PY'
import sys

from huggingface_hub import snapshot_download

repo, revision, dest = sys.argv[1:4]
snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=dest, max_workers=16)
PY
        python -m lite.gym.envs.webharbor.v1.catalog --tasks-root "$download" \
            --out "$CATALOG.new" --tests-out "$tests_new"
        rm -rf "$CACHE_DIR/tests"
        mv "$tests_new" "$CACHE_DIR/tests"
        mv "$CATALOG.new" "$CATALOG"
    )
}

# Unique site images of the catalog tasks picked by: --all | --subset NAME | --sites a,b
select_images() {
    require_catalog
    python - "$CATALOG" "$@" <<'PY'
import json
import sys

catalog = json.load(open(sys.argv[1]))
args = sys.argv[2:]
if args == ["--all"]:
    rows = list(catalog.values())
elif len(args) == 2 and args[0] == "--subset":
    rows = [r for r in catalog.values() if args[1] in r["subsets"]]
elif len(args) == 2 and args[0] == "--sites":
    sites = set(args[1].split(","))
    rows = [r for r in catalog.values() if r["site"] in sites]
else:
    sys.exit("select with --all | --subset NAME | --sites a,b")
if not rows:
    sys.exit(f"no catalog tasks match {' '.join(args)}")
print("\n".join(sorted({r["site_image"] for r in rows})))
PY
}

pull() {
    local mirror="${WEBHARBOR_V1_REGISTRY_MIRROR:-}" images image src
    images="$(select_images "$@")"
    for image in $images; do
        if image_exists "$image"; then
            log "$image present"
            continue
        fi
        src="${mirror:+$mirror/}$image"
        log "docker pull $src"
        docker pull -q "$src" >/dev/null
        if [ "$src" != "$image" ]; then
            docker tag "$src" "$image"
            docker rmi "$src" >/dev/null
        fi
    done
}

# One gzip'd `docker save` archive (shared base layers stored once) + its image list.
save() {
    local dir="${1:?usage: $0 save DIR (--all | --subset NAME | --sites a,b)}"
    shift
    local images
    images="$(select_images "$@")"
    mkdir -p "$dir"
    # shellcheck disable=SC2086  # one image per word
    docker save $images | gzip -1 > "$dir/webharbor-v1-sites.tar.gz"
    printf '%s\n' $images > "$dir/webharbor-v1-sites.txt"
    log "saved $(wc -l < "$dir/webharbor-v1-sites.txt") images to $dir/webharbor-v1-sites.tar.gz"
}

load() {
    local dir="${1:?usage: $0 load DIR}"
    docker load -i "$dir/webharbor-v1-sites.tar.gz"
}

status() {
    if [ -f "$CATALOG" ]; then
        python - "$CATALOG" <<'PY'
import collections
import json
import sys

catalog = json.load(open(sys.argv[1]))
subsets = collections.Counter(s for r in catalog.values() for s in r["subsets"])
judged = sum(r["uses_llm_judge"] for r in catalog.values())
print(f"catalog: {len(catalog)} tasks; subsets {dict(sorted(subsets.items()))}; {judged} need an LLM judge")
PY
        echo "tests archives: $(ls "$CACHE_DIR/tests" 2>/dev/null | wc -l) sites in $CACHE_DIR/tests"
    else
        echo "catalog: MISSING ($CATALOG) -- run: $0 tasks"
    fi
    # The browser image the env runs: server_kwargs.browser_image of the env
    # config (honors WEBHARBOR_V1_CONFIG).
    local browser_image
    browser_image="$(python - "$ENV_DIR" <<'PY'
import sys

from lite.gym.utils import config

print(config.load(sys.argv[1]).server_kwargs["browser_image"])
PY
)"
    if image_exists "$browser_image"; then
        if image_is_fresh "$browser_image" webharbor.webvoyager; then
            echo "browser image: $browser_image (fresh)"
        else
            echo "browser image: $browser_image STALE -- see lite/gym/envs/webharbor/webvoyager/scripts/install.sh"
        fi
    else
        echo "browser image: MISSING $browser_image -- see lite/gym/envs/webharbor/webvoyager/scripts/install.sh"
    fi
    if [ -f "$CATALOG" ]; then
        local total=0 present=0 image
        for image in $(select_images --all); do
            total=$((total + 1))
            if image_exists "$image"; then present=$((present + 1)); fi
        done
        echo "site images: $present/$total present"
    fi
}

cmd="${1:-status}"
shift || true
case "$cmd" in
    tasks)  tasks ;;
    pull)   pull "$@" ;;
    save)   save "$@" ;;
    load)   load "$@" ;;
    status) status ;;
    *)      echo "Usage: $0 [tasks|pull|save|load|status]" >&2; exit 1 ;;
esac
