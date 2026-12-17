# Source after building the SDK so only the test command uses the proxy.
if [[ "$1" != staging/ftqa ]]; then
  return 0
fi

# Vendored from chalk-private at 8803bc7cb02, .buildkite/plugins/tailscale-buildkite-plugin/lib/tailscale.sh.
source .buildkite/vendor/tailscale.sh
CHALK_TAILSCALE_TAGS='tag:ci'
# Check the gateway shared by the function queue and workload URLs.
: "${CHALK_TAILSCALE_ROUTE_HOST:?Set the staging gateway hostname}"
trap bk_tailscale_stop EXIT
bk_tailscale_start
bk_tailscale_export_proxy
