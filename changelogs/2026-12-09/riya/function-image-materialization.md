# Function image materialization

- Functions and Classes preserve materialized images exactly, checking their runtime dependencies at startup instead of installing replacements. Image.with_name() defers publishing until a build or deployment produces its final image. Pending names survive JSON serialization, inherited Python paths are preserved, and publication failures explicitly report that the Function version was registered.
