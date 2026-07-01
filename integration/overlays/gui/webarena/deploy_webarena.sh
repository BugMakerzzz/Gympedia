#!/bin/bash
# Deploy the 5 WebArena websites locally (Map is intentionally skipped).
#
# Idempotent: existing containers with the same name are removed and recreated.
# Assumes the image tars / zim have already been downloaded to $IMG_DIR.
#
# Usage:
#   bash deploy_webarena.sh [HOST] [IMG_DIR]
#
#   HOST     hostname/IP the sites are served on (default: 210.75.240.139)
#   IMG_DIR  directory with the downloaded tars/zim
#            (default: /data/ljc/webarena_images)
#
# After it finishes, `source setup_env.sh $HOST` then renew cookies with
# `bash prepare.sh` (or rely on the wrapper's auto_login_on_reset).
set -uo pipefail

HOST="${1:-210.75.240.139}"
IMG_DIR="${2:-/data/ljc/webarena_images}"
WA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SHOPPING_TAR="$IMG_DIR/shopping_final_0712.tar"
ADMIN_TAR="$IMG_DIR/shopping_admin_final_0719.tar"
GITLAB_TAR="$IMG_DIR/gitlab-populated-final-port8023.tar"
FORUM_TAR="$IMG_DIR/postmill-populated-exposed-withimg.tar"
WIKI_ZIM="$IMG_DIR/wikipedia_en_all_maxi_2022-05.zim"

log() { echo "[$(date +%H:%M:%S)] $*"; }

wait_for_downloads() {
    log "Waiting for downloads in $IMG_DIR to finish..."
    declare -A TARGET=(
        ["$SHOPPING_TAR"]=67575898112
        ["$ADMIN_TAR"]=9640032256
        ["$GITLAB_TAR"]=77755595776
        ["$FORUM_TAR"]=53435097088
        ["$WIKI_ZIM"]=95199730590
    )
    while true; do
        local all_done=1
        for f in "${!TARGET[@]}"; do
            local cur
            cur=$(stat -c%s "$f" 2>/dev/null || echo 0)
            if [ "$cur" -lt "${TARGET[$f]}" ]; then all_done=0; fi
        done
        if pgrep -x wget >/dev/null 2>&1; then all_done=0; fi
        if [ "$all_done" -eq 1 ]; then break; fi
        sleep 60
    done
    log "All downloads complete."
}

recreate() {  # recreate NAME -- docker run args...
    local name="$1"; shift
    [ "$1" = "--" ] && shift
    if docker ps -aq -f "name=^${name}$" | grep -q .; then
        log "Removing existing container '$name'"
        docker rm -f "$name" >/dev/null 2>&1
    fi
    log "Starting container '$name'"
    docker run "$@"
}

main() {
    wait_for_downloads

    log "Loading shopping image";       docker load --input "$SHOPPING_TAR"
    log "Loading shopping_admin image"; docker load --input "$ADMIN_TAR"
    log "Loading gitlab image";         docker load --input "$GITLAB_TAR"
    log "Loading forum image";          docker load --input "$FORUM_TAR"
    docker pull ghcr.io/kiwix/kiwix-serve:3.3.0 || true

    recreate shopping       -- --name shopping       -p 7770:80 -d shopping_final_0712
    recreate shopping_admin -- --name shopping_admin -p 7780:80 -d shopping_admin_final_0719
    recreate gitlab         -- --name gitlab -d -p 8023:8023 gitlab-populated-final-port8023 /opt/gitlab/embedded/bin/runsvdir-start
    recreate forum          -- --name forum          -p 9999:80 -d postmill-populated-exposed-withimg
    recreate wikipedia      -- --name wikipedia -d -v "$IMG_DIR":/data -p 8888:80 \
        ghcr.io/kiwix/kiwix-serve:3.3.0 wikipedia_en_all_maxi_2022-05.zim

    log "Waiting 60s for shopping/forum to boot..."; sleep 60

    log "Configuring shopping base_url"
    docker exec shopping /var/www/magento2/bin/magento setup:store-config:set --base-url="http://${HOST}:7770"
    docker exec shopping mysql -u magentouser -pMyPassword magentodb -e \
        "UPDATE core_config_data SET value=\"http://${HOST}:7770/\" WHERE path = \"web/secure/base_url\";"
    docker exec shopping /var/www/magento2/bin/magento cache:flush

    log "Configuring shopping_admin base_url"
    docker exec shopping_admin /var/www/magento2/bin/magento setup:store-config:set --base-url="http://${HOST}:7780"
    docker exec shopping_admin mysql -u magentouser -pMyPassword magentodb -e \
        "UPDATE core_config_data SET value=\"http://${HOST}:7780/\" WHERE path = \"web/secure/base_url\";"
    docker exec shopping_admin php /var/www/magento2/bin/magento config:set admin/security/password_is_forced 0
    docker exec shopping_admin php /var/www/magento2/bin/magento config:set admin/security/password_lifetime 0
    docker exec shopping_admin /var/www/magento2/bin/magento cache:flush

    log "Waiting up to 5 min for gitlab to boot..."; sleep 300
    log "Configuring gitlab external_url"
    docker exec gitlab update-permissions || true
    docker exec gitlab sed -i "s|^external_url.*|external_url 'http://${HOST}:8023'|" /etc/gitlab/gitlab.rb
    docker exec gitlab gitlab-ctl reconfigure || true

    # Known issue: GitLab can return 502 after first boot. Recover the DB.
    gl_code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 "http://${HOST}:8023" || echo ERR)
    if [ "$gl_code" = "502" ]; then
        log "GitLab returned 502, applying postgres recovery..."
        docker exec gitlab rm -f /var/opt/gitlab/postgresql/data/postmaster.pid || true
        docker exec -u gitlab-psql gitlab /opt/gitlab/embedded/bin/pg_resetwal -f /var/opt/gitlab/postgresql/data || true
        docker exec gitlab gitlab-ctl restart || true
        sleep 60
    fi

    log "=== Health check ==="
    for pair in "Shopping:7770" "ShoppingAdmin:7780" "Forum:9999" "Wikipedia:8888" "GitLab:8023"; do
        nm="${pair%%:*}"; port="${pair##*:}"
        code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 "http://${HOST}:${port}" || echo "ERR")
        log "  ${nm} (${port}): ${code}"
    done
    log "Deployment finished. Run: source setup_env.sh ${HOST}"
}

main "$@"
