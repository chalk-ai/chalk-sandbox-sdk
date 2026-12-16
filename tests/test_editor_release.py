from pathlib import Path
import tempfile
import unittest

from scripts.prepare_editor_image import extract_driver, prepare_image

SOURCE = """const DEPLOY_DRIVER_PATH = "/opt/chalk/deploy_driver.py";
const EDITOR_SANDBOX_BASE_IMAGE = "python:3.14-slim-trixie";
const DEPLOY_DRIVER_SOURCE = String.raw`driver`;
"""


class EditorReleaseTests(unittest.TestCase):
    def test_tag_matches_function_editor_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context = Path(tmp)
            source = context / "editor.ts"
            source.write_text(SOURCE)
            (
                context / "chalkcompute-2.13.14-cp314-cp314-manylinux_2_28_x86_64.whl"
            ).touch()
            self.assertEqual(
                prepare_image(source, context),
                "py314-slim-trixie-2.13.14-b4def8217cadae26d4da633fd2a4e58e326cbb5d570afdc3989484da07af3579",
            )
            self.assertEqual((context / "deploy_driver.py").read_bytes(), b"driver")

    def test_preserves_raw_escapes_and_trailing_newline(self) -> None:
        source = SOURCE.replace("`driver`", "`print('\\n')\n`")
        self.assertEqual(extract_driver(source), b"print('\\n')\n")

    def test_rejects_incompatible_editor_source(self) -> None:
        for source in (
            SOURCE.replace("3.14", "3.15"),
            SOURCE.replace("/opt/chalk", "/tmp"),
            SOURCE.replace("`driver`", "`${driver}`"),
            SOURCE.replace("String.raw", ""),
            SOURCE + SOURCE,
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                extract_driver(source)
