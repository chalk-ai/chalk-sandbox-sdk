"""Offline tests for the release tool installer. No SDK or GitHub access needed."""

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from scripts.install_release_tools import download, install


class ReleaseToolsTests(unittest.TestCase):
    def test_partial_response_is_discarded_before_retry(self) -> None:
        payload = b"complete archive"
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                requests.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:3] if len(requests) == 1 else payload)

        with (
            tempfile.TemporaryDirectory() as tmp,
            HTTPServer(("127.0.0.1", 0), Handler) as server,
        ):
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/archive"
                archive = Path(tmp) / "archive"
                with patch.dict("os.environ", {"no_proxy": "127.0.0.1"}):
                    download(url, hashlib.sha256(payload).hexdigest(), archive)
                self.assertEqual(archive.read_bytes(), payload)
                self.assertEqual(requests, ["/archive", "/archive"])
            finally:
                server.shutdown()
                thread.join()

    def test_checksum_mismatch_stops_before_extraction(self) -> None:
        def corrupt_download(args, *, check):
            self.assertTrue(check)
            self.assertEqual(args[0], "curl")
            Path(args[args.index("--output") + 1]).write_bytes(b"corrupt")

        with tempfile.TemporaryDirectory() as tmp:
            with patch(
                "scripts.install_release_tools.subprocess.run", corrupt_download
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    install(Path(tmp), "Darwin", "x86_64")

    def test_tools_match_build_host(self) -> None:
        for system, arch, expected in [
            ("Darwin", "x86_64", ["protoc-25.3-osx-universal_binary.zip"]),
            ("Darwin", "arm64", ["protoc-25.3-osx-universal_binary.zip"]),
            (
                "Linux",
                "aarch64",
                [
                    "protoc-25.3-linux-aarch_64.zip",
                    "maturin-aarch64-unknown-linux-musl.tar.gz",
                ],
            ),
            (
                "Linux",
                "x86_64",
                [
                    "protoc-25.3-linux-x86_64.zip",
                    "maturin-x86_64-unknown-linux-musl.tar.gz",
                ],
            ),
        ]:
            with (
                self.subTest(system=system, arch=arch),
                tempfile.TemporaryDirectory() as tmp,
            ):
                with (
                    patch("scripts.install_release_tools.download") as fetch,
                    patch("scripts.install_release_tools.subprocess.run"),
                ):
                    install(Path(tmp), system, arch)
                self.assertEqual(
                    [Path(call.args[0]).name for call in fetch.call_args_list], expected
                )
