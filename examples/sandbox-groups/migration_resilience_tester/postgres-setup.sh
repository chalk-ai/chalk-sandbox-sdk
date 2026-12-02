#!/usr/bin/env bash
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/postgres-env.sh"

mkdir -m 700 "$PGHOST"
initdb -D "$PGDATA" --no-locale > /dev/null
echo "unix_socket_directories = '$PGHOST'" >> "$PGDATA/postgresql.conf"
echo "listen_addresses = ''" >> "$PGDATA/postgresql.conf"
pg_ctl -D "$PGDATA" -l "$PGHOST/server.log" -w start
psql -Xqv ON_ERROR_STOP=1 <<'SQL'
CREATE TABLE account (id integer PRIMARY KEY, balance integer NOT NULL);
INSERT INTO account VALUES (1, 10), (2, 20);
CREATE TABLE migration (version integer PRIMARY KEY);
SQL
if [[ "$1" == control ]]; then
    psql -XAtqc 'SELECT pg_postmaster_start_time()' > "$PGHOST/control-start"
fi
