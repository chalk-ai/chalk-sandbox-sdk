# Function image materialization

- Functions and Classes preserve materialized images exactly, checking their runtime dependencies at startup instead of installing replacements. Image.with_name() defers publishing until a build or deployment produces its final image.
