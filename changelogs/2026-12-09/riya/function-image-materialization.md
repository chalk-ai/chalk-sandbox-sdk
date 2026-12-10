# Function image materialization

- Functions and Classes preserve materialized images exactly without installing runtime replacements. Image.with_name() preserves the selected alias and defers publishing until a build or deployment produces its final image. Pending names survive JSON serialization, inherited Python paths are preserved, and publication failures explicitly report that the Function version was registered.
