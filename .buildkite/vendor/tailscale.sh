if [[ -z ${BK_TAILSCALE_VERSION+x} ]]; then
  readonly BK_TAILSCALE_VERSION=1.106.5
  readonly BK_TAILSCALE_AMD64_SHA256=260dac5f494b7cac5f15afcf52231295e225d7d4200d3cee5af8ba53bc6ccf60
  readonly BK_TAILSCALE_ARM64_SHA256=1b73d75f98f3cbc86783b6a8354e1c1935946b025703311cf3dee2ba473b0c14
fi

bk_tailscale_require_config() {
  : "${BUILDKITE_JOB_ID:?Run this from a Buildkite job}"
  : "${CHALK_TAILSCALE_CLIENT_ID:?Set the Tailscale trust credential client ID}"
  : "${CHALK_TAILSCALE_AUDIENCE:?Set the Tailscale trust credential audience}"
  : "${CHALK_TAILSCALE_TAGS:?Set the Tailscale tags granted by the trust credential}"
  command -v buildkite-agent >/dev/null
}

bk_tailscale_install_if_needed() {
  if command -v tailscale >/dev/null && command -v tailscaled >/dev/null; then
    return
  fi

  local arch checksum package archive
  case "$(uname -s):$(uname -m)" in
    Linux:x86_64)
      arch=amd64
      checksum=$BK_TAILSCALE_AMD64_SHA256
      ;;
    Linux:aarch64)
      arch=arm64
      checksum=$BK_TAILSCALE_ARM64_SHA256
      ;;
    *)
      echo 'Install tailscale and tailscaled on this runner before enrolling' >&2
      return 1
      ;;
  esac

  # The Bazel runner does not ship Tailscale. Pin and verify binaries fetched by jobs.
  package="tailscale_${BK_TAILSCALE_VERSION}_${arch}"
  archive="$CHALK_TAILSCALE_RUN_DIR/$package.tgz"
  curl -fsSL --retry 2 --connect-timeout 10 --max-time 60 -o "$archive" \
    "https://pkgs.tailscale.com/stable/$package.tgz"
  printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c -
  tar -xzf "$archive" -C "$CHALK_TAILSCALE_RUN_DIR" "$package/tailscale" "$package/tailscaled"
  export PATH="$CHALK_TAILSCALE_RUN_DIR/$package:$PATH"
}

bk_tailscale_start() {
  bk_tailscale_require_config

  if [[ -n ${CHALK_TAILSCALE_RUN_DIR:-} ]]; then
    echo 'Tailscale is already configured for this job' >&2
    return 1
  fi

  export CHALK_TAILSCALE_RUN_DIR
  CHALK_TAILSCALE_RUN_DIR=$(mktemp -d "${TMPDIR:-/tmp}/chalk-buildkite-tailscale.XXXXXX")
  chmod 700 "$CHALK_TAILSCALE_RUN_DIR"
  export CHALK_TAILSCALE_SOCKET="$CHALK_TAILSCALE_RUN_DIR/tailscaled.sock"
  export CHALK_TAILSCALE_PROXY_ADDRESS="127.0.0.1:${CHALK_TAILSCALE_PROXY_PORT:-1080}"

  bk_tailscale_install_if_needed

  echo '--- Enroll this job in Tailscale'
  # Plugin hooks exit before the command starts, so detach the daemon from the
  # hook shell while retaining its PID for the pre-exit cleanup hook.
  nohup tailscaled --tun=userspace-networking --state=mem: --statedir="$CHALK_TAILSCALE_RUN_DIR" \
    --socket="$CHALK_TAILSCALE_SOCKET" --outbound-http-proxy-listen="$CHALK_TAILSCALE_PROXY_ADDRESS" \
    >"$CHALK_TAILSCALE_RUN_DIR/tailscaled.log" 2>&1 200>&- 3>&- <&- &
  export CHALK_TAILSCALE_DAEMON_PID=$!
  disown "$CHALK_TAILSCALE_DAEMON_PID" 2>/dev/null || true

  local attempt
  for (( attempt = 0; attempt < 100; attempt++ )); do
    tailscale --socket="$CHALK_TAILSCALE_SOCKET" status --json >/dev/null 2>&1 && break
    kill -0 "$CHALK_TAILSCALE_DAEMON_PID" 2>/dev/null || break
    sleep 0.1
  done
  if ! tailscale --socket="$CHALK_TAILSCALE_SOCKET" status --json >/dev/null 2>&1; then
    echo 'tailscaled did not start its local socket' >&2
    sed -n '1,160p' "$CHALK_TAILSCALE_RUN_DIR/tailscaled.log" >&2 || true
    bk_tailscale_stop
    return 1
  fi

  local token_file="$CHALK_TAILSCALE_RUN_DIR/oidc.jwt"
  local -a oidc_args=(--audience "$CHALK_TAILSCALE_AUDIENCE" --skip-redaction)
  if [[ -n ${CHALK_TAILSCALE_SUBJECT_CLAIM:-} ]]; then
    oidc_args+=(--subject-claim "$CHALK_TAILSCALE_SUBJECT_CLAIM")
  fi
  if [[ -n ${CHALK_TAILSCALE_OIDC_CLAIMS:-} ]]; then
    oidc_args+=(--claim "$CHALK_TAILSCALE_OIDC_CLAIMS")
  fi
  # Some command containers lack the agent redaction socket. The JWT only touches this private file.
  (umask 077; buildkite-agent oidc request-token "${oidc_args[@]}" > "$token_file")
  tailscale --socket="$CHALK_TAILSCALE_SOCKET" up --timeout=45s \
    --client-id="$CHALK_TAILSCALE_CLIENT_ID" --id-token="file:$token_file" \
    --advertise-tags="$CHALK_TAILSCALE_TAGS" --hostname="bk-$BUILDKITE_JOB_ID" \
    --accept-routes --accept-dns
  rm -f -- "$token_file"

  export CHALK_TAILSCALE_PROXY_URL="http://$CHALK_TAILSCALE_PROXY_ADDRESS"
  if [[ -n ${CHALK_TAILSCALE_ROUTE_HOST:-} ]]; then
    # Resolving the domain lets a Tailscale app connector discover and advertise its route.
    timeout 15s tailscale --socket="$CHALK_TAILSCALE_SOCKET" dns query "$CHALK_TAILSCALE_ROUTE_HOST"
    curl --proxy "$CHALK_TAILSCALE_PROXY_URL" --noproxy '' --http2 --connect-timeout 5 --max-time 8 \
      --retry 3 --retry-all-errors --silent --show-error --output /dev/null \
      "https://$CHALK_TAILSCALE_ROUTE_HOST/"
  fi
}

bk_tailscale_export_proxy() {
  : "${CHALK_TAILSCALE_PROXY_URL:?Start Tailscale before exporting its proxy}"

  # Keep cloud credentials and control-plane calls on the runner's direct path.
  local bypass='localhost,127.0.0.1,::1,metadata.google.internal,169.254.169.254,googleapis.com,buildkite.com'
  if [[ -n ${no_proxy:-${NO_PROXY:-}} ]]; then
    bypass="${no_proxy:-$NO_PROXY},$bypass"
  fi
  export HTTP_PROXY="$CHALK_TAILSCALE_PROXY_URL"
  export HTTPS_PROXY="$CHALK_TAILSCALE_PROXY_URL"
  export http_proxy="$CHALK_TAILSCALE_PROXY_URL"
  export https_proxy="$CHALK_TAILSCALE_PROXY_URL"
  export NO_PROXY="$bypass"
  export no_proxy="$bypass"
}

bk_tailscale_stop() {
  if [[ ${CHALK_TAILSCALE_DAEMON_PID:-} =~ ^[0-9]+$ ]]; then
    kill "$CHALK_TAILSCALE_DAEMON_PID" 2>/dev/null || true
    wait "$CHALK_TAILSCALE_DAEMON_PID" 2>/dev/null || true
  fi
  if [[ -n ${CHALK_TAILSCALE_RUN_DIR:-} && -d $CHALK_TAILSCALE_RUN_DIR ]]; then
    rm -rf -- "$CHALK_TAILSCALE_RUN_DIR"
  fi
  unset CHALK_TAILSCALE_DAEMON_PID CHALK_TAILSCALE_RUN_DIR CHALK_TAILSCALE_SOCKET
}
