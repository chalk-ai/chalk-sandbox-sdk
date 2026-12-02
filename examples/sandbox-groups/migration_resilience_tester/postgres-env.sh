export PATH="/usr/lib/postgresql/16/bin:$PATH"
export PGHOST=/tmp/migration-socket PGDATA=/tmp/migration-data PGDATABASE=postgres
migration=$(cat "$(dirname "${BASH_SOURCE[0]}")/migration.sql")
