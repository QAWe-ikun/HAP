#!/usr/bin/env bash
# Source this file from WSL. FlClash must keep "Allow LAN" enabled.

_sage_windows_host() {
    if [ -n "${WINDOWS_PROXY_HOST:-}" ]; then
        printf '%s\n' "${WINDOWS_PROXY_HOST}"
        return
    fi

    ip route show default 2>/dev/null | awk 'NR == 1 { print $3 }'
}

sage_proxy_on() {
    local host port proxy
    host="$(_sage_windows_host)"
    port="${WINDOWS_PROXY_PORT:-7890}"

    if [ -z "${host}" ]; then
        echo '[proxy] Cannot determine the Windows host IP.' >&2
        return 1
    fi

    proxy="http://${host}:${port}"
    export http_proxy="${proxy}"
    export https_proxy="${proxy}"
    export HTTP_PROXY="${proxy}"
    export HTTPS_PROXY="${proxy}"
    export no_proxy="localhost,127.0.0.1,::1,${host}${NO_PROXY:+,${NO_PROXY}}"
    export NO_PROXY="${no_proxy}"

    echo "[proxy] enabled: ${proxy}"
}

sage_proxy_off() {
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    unset no_proxy NO_PROXY
    echo '[proxy] disabled for this shell'
}

sage_proxy_status() {
    printf 'http_proxy=%s\n' "${http_proxy:-<disabled>}"
    printf 'https_proxy=%s\n' "${https_proxy:-<disabled>}"
    printf 'no_proxy=%s\n' "${no_proxy:-<unset>}"
}

sage_proxy_test() {
    local host port proxy
    host="$(_sage_windows_host)"
    port="${WINDOWS_PROXY_PORT:-7890}"
    proxy="http://${host}:${port}"

    if ! timeout 3 bash -c "</dev/tcp/${host}/${port}" 2>/dev/null; then
        echo "[proxy] Cannot reach ${host}:${port}. Check FlClash and Windows Firewall." >&2
        return 1
    fi

    if command -v curl >/dev/null 2>&1; then
        echo "[proxy] TCP reachable; testing HTTPS through ${proxy} ..."
        curl --proxy "${proxy}" --connect-timeout 8 --max-time 15 \
            --silent --show-error --output /dev/null \
            --write-out '[proxy] HTTPS status: %{http_code}\n' \
            https://pypi.org/simple/
    else
        echo "[proxy] TCP reachable: ${host}:${port}"
    fi
}

case "${1:-on}" in
    on|enable) sage_proxy_on ;;
    off|disable) sage_proxy_off ;;
    status) sage_proxy_status ;;
    test) sage_proxy_test ;;
    *)
        echo "Usage: source ${BASH_SOURCE[0]} [on|off|status|test]" >&2
        return 2 2>/dev/null || exit 2
        ;;
esac
