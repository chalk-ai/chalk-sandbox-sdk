#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.11"
# dependencies = ["chalkcompute>=2.16.0"]
# ///
"""Host a website in your Chalk environment from a directory of built files.

An app is a website Chalk serves for an environment. Visitors sign in with
Chalk, and only members of the environment get in. All you provide is a name
and the directory your site builds into: `dist/` for Vite, `out/` for a Next.js
static export, `build/` for Create React App, or, as here, a folder of plain
HTML.

**This example leaves the app running.** A hosted site is only useful while it
is up, so the script prints its URL and exits. The app keeps serving, and keeps
consuming capacity, until you run this script again with `--delete`.

Running the script again with the same name redeploys the site. The served
files become exactly the directory's files: a page you deleted locally is gone
from the site too.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chalkcompute import App

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "directory",
    nargs="?",
    type=Path,
    default=Path(__file__).parent / "site",
    help="directory holding the built site, with index.html at its top",
)
parser.add_argument(
    "--name",
    default="hello-app",
    help="app name; it becomes part of the site's hostname",
)
parser.add_argument(
    "--spa",
    action="store_true",
    help="serve index.html for unknown paths, for sites that route in the browser",
)
parser.add_argument("--delete", action="store_true", help="delete the app and exit")
args = parser.parse_args()

if args.delete:
    App.from_name(args.name).delete()
    print(f"Deleted {args.name}.")
else:
    # The name is stable on purpose: the same name means the same site and URL.
    # spa_fallback=None leaves the app's current setting as it is.
    app = App(
        args.name,
        local_source=args.directory,
        spa_fallback=True if args.spa else None,
    )
    # run() creates the app on first use, uploads the directory and deploys it.
    # wait_ready() returns once the site is serving.
    app.run().wait_ready()
    print(f"{app.name} is live at {app.url}")
