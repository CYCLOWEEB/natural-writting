import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import serve


class ColabTests(unittest.TestCase):
    def test_notebook_launches_website_in_colab(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks/run_on_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cell = next(
            cell for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "RUN_WEB_UI = " in "".join(cell["source"])
        )
        source = "".join(cell["source"])

        display_website = Mock()
        modules = {
            "google.colab.output": SimpleNamespace(serve_kernel_port_as_iframe=display_website),
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        }

        def run_magic(name, command):
            self.assertEqual(name, "run")
            script, *arguments = command.split()
            self.assertEqual(script, "serve.py")
            serve.main(arguments)

        with (
            TemporaryDirectory() as out,
            patch.dict("sys.modules", modules),
            patch.object(serve, "OUT", out),
            patch.object(serve, "_in_colab", return_value=True),
            patch.object(serve, "_stop_previous"),
            patch.object(serve, "_say"),
            patch.object(serve, "start_app", return_value=(None, True)) as start_app,
            patch.object(serve, "start_tunnel") as start_tunnel,
        ):
            exec(source, {"get_ipython": lambda: SimpleNamespace(run_line_magic=run_magic)})

        start_app.assert_called_once_with(7860, "eruku", False)
        display_website.assert_called_once_with(7860, height=900)
        start_tunnel.assert_not_called()

    def test_colab_reports_server_startup_failure(self):
        display_website = Mock()
        modules = {"google.colab.output": SimpleNamespace(serve_kernel_port_as_iframe=display_website)}

        with (
            TemporaryDirectory() as out,
            patch.dict("sys.modules", modules),
            patch.object(serve, "OUT", out),
            patch.object(serve, "_in_colab", return_value=True),
            patch.object(serve, "_stop_previous"),
            patch.object(serve, "_say"),
            patch.object(serve, "_tail", return_value="test startup error"),
            patch.object(serve, "start_app", return_value=(None, False)),
        ):
            with self.assertRaisesRegex(RuntimeError, "step 5"):
                serve.main(["--no-tunnel", "--backend", "eruku"])

        display_website.assert_not_called()
