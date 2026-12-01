#!/usr/bin/env bash
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/postgres-env.sh"

sql() { psql -XAtqv ON_ERROR_STOP=1 -v VERBOSITY=verbose -c "$1"; }
start_sleeper() {
    PGAPPNAME=migration_fixture sql "$1; SELECT pg_sleep(180); COMMIT" >"$PGHOST/client.log" 2>&1 &
    session=$!
    for attempt in {1..100}; do
        backend=$(sql "SELECT pid FROM pg_stat_activity WHERE application_name='migration_fixture' AND wait_event='PgSleep'")
        if [[ -n "$backend" ]]; then return; fi
        sleep 0.1
    done
    echo 'Fixture did not reach the pre-commit barrier' >&2
    exit 1
}
check_sqlstate() {
    if ! grep -Eq "(ERROR|FATAL):[[:space:]]+$1:" "$2"; then
        cat "$2" >&2
        echo "Expected SQLSTATE $1" >&2
        exit 1
    fi
}
expect_error() {
    if sql "$1" >"$PGHOST/error" 2>&1; then
        echo 'Expected transaction failure' >&2
        exit 1
    fi
    check_sqlstate "$2" "$PGHOST/error"
}
report_fault() { printf 'fault-injected: %s\n' "$1"; }

case "$1" in
    control) ;;
    server-crash|cancel-query|terminate-backend)
        start_sleeper "BEGIN; $migration"
        case "$1" in
            server-crash) pg_ctl -D "$PGDATA" -m immediate -w stop ;;
            cancel-query) [[ $(sql "SELECT pg_cancel_backend($backend)") == t ]] ;;
            terminate-backend) [[ $(sql "SELECT pg_terminate_backend($backend)") == t ]] ;;
        esac
        if wait "$session"; then
            echo 'Expected the pre-commit session to fail' >&2
            exit 1
        fi
        case "$1" in
            server-crash)
                report_fault 'PostgreSQL stopped immediately'
                pg_ctl -D "$PGDATA" -l "$PGHOST/server.log" -w start
                ;;
            cancel-query)
                check_sqlstate 57014 "$PGHOST/client.log"
                report_fault 'Query canceled (57014)'
                ;;
            terminate-backend)
                check_sqlstate 57P01 "$PGHOST/client.log"
                report_fault 'Backend terminated (57P01)'
                ;;
        esac
        ;;
    lock-timeout)
        start_sleeper 'BEGIN; LOCK TABLE account IN ACCESS EXCLUSIVE MODE'
        expect_error "BEGIN; SET LOCAL lock_timeout='250ms'; $migration COMMIT" 55P03
        report_fault 'Lock timeout (55P03)'
        [[ $(sql "SELECT pg_terminate_backend($backend)") == t ]]
        if wait "$session"; then exit 1; fi
        ;;
    constraint-error)
        expect_error "BEGIN; $migration INSERT INTO account VALUES (1, 0); COMMIT" 23505
        report_fault 'Duplicate key (23505)'
        ;;
    explicit-rollback)
        sql "BEGIN; $migration ROLLBACK"
        report_fault 'Explicit ROLLBACK executed'
        ;;
    replay-after-commit) sql "BEGIN; $migration COMMIT" ;;
    *) exit 2 ;;
esac
