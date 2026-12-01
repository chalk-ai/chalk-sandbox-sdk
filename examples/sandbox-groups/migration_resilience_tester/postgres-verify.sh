#!/usr/bin/env bash
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/postgres-env.sh"

sql() { psql -XAtqv ON_ERROR_STOP=1 -c "$1"; }
state="SELECT string_agg(id || ':' || balance, ',' ORDER BY id) || '/' ||
       (SELECT count(*) FROM migration) FROM account"
if [[ "$1" == control ]]; then
    [[ $(sql 'SELECT pg_postmaster_start_time()') == "$(cat "$PGHOST/control-start")" ]]
    echo 'Control database stayed up across the sibling crash'
fi
before=$(sql "$state")
if [[ "$1" == replay-after-commit ]]; then
    [[ "$before" == '1:15,2:25/1' ]]
else
    [[ "$before" == '1:10,2:20/0' ]]
fi
sql "BEGIN; $migration COMMIT"
sql "BEGIN; $migration COMMIT"
[[ $(sql "$state") == '1:15,2:25/1' ]]
[[ $(sql 'SELECT version FROM migration') == 1 ]]
echo "Verified balances 15 and 25, migration 1 recorded once after replay"
case "$1" in
    control) echo 'Stayed up across sibling crash' ;;
    replay-after-commit) echo 'Replay kept one migration' ;;
esac
