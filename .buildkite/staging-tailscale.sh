# Source after building the SDK so only the test command uses the proxy.
if [[ "$1" != staging/ftqa ]]; then
  return 0
fi

source "$CHALK_TAILSCALE_ACTIVATE"
