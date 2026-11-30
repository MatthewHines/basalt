"""Window admission (local patch, 11-30): while a swarm-window marker is live, a generation
request may NOT auto-load an unloaded model — the plan-once law would pin a crowd-sized cache
plan beside the window's guest (SUBAGENT-ORCHESTRATION.md rows 52-55). The endpoint load
(explicit) is exempt but loud and flagged in v1_status; malformed/expired/missing markers fail
open; the first clean auto-load clears the flag."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import CONFIG_VERSION, MODEL_OPTIONS, build_parser, model_settings  # noqa: E402
from serve.engine.errors import GpuBusy  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class DownEngine(MockEngine):
    """The parked primary: an engine that answers alive() false. These tests never let a real
    load run — they patch the service's _ensure_loaded — only the admission gate is exercised."""

    def alive(self):
        return False


class WindowHold(unittest.TestCase):

    def setUp(self):
        import tempfile
        tok = ByteTokenizer()
        self.svc = Service(DownEngine(tok, "ok", max_context=CTX), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc._ensure_loaded = lambda: None          # admission is the unit; the load itself isn't
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.marker = Path(tmp.name) / "background-review-defer"
        self.svc.window_hold_path = str(self.marker)

    def hold(self, token):
        self.marker.write_text(f"{token} /tmp/some/window/dir\n")

    def test_live_marker_refuses_auto_load(self):
        self.hold(int(time.time()) + 60)
        with self.assertRaises(GpuBusy) as cm:
            self.svc.load()                              # a generation request: gated
        self.assertIn("swarm window", str(cm.exception))
        self.assertIsNone(self.svc.window_load_note)     # a refusal is not a forced load

    def test_live_marker_admits_explicit_and_flags(self):
        self.hold(int(time.time()) + 60)
        self.svc.load(explicit=True)                     # the closer/operator endpoint: exempt
        note = self.svc.window_load_note
        self.assertIsNotNone(note)
        self.assertAlmostEqual(note["at"], int(time.time()), delta=5)
        self.assertIn("window_load", self.svc.v1_status())
        self.assertIsNotNone(self.svc.v1_status()["window_load"])

    def test_expired_marker_fails_open_and_clears_the_flag(self):
        self.hold(int(time.time()) + 60)
        self.svc.load(explicit=True)
        self.assertIsNotNone(self.svc.window_load_note)
        self.hold(int(time.time()) - 1)                  # window closed: the next auto-load runs
        self.svc.load()
        self.assertIsNone(self.svc.window_load_note)     # the clean auto-load is the all-clear

    def test_malformed_or_missing_marker_fails_open(self):
        self.hold("not-an-epoch")
        self.svc.load()                                  # malformed: no hold
        self.marker.unlink()
        self.svc.load()                                  # missing: no hold (unreadable twin)

    def test_unset_path_is_dead_code(self):            # the guest, and every deployment without the flag
        self.hold(int(time.time()) + 600)                # a live marker is present but unseen
        self.svc.window_hold_path = ""
        self.svc.load()

    def test_loaded_engine_is_never_gated(self):
        self.hold(int(time.time()) + 60)
        engine = self.svc.engine
        engine.alive = lambda: True                      # a loaded primary answers mid-window
        try:
            self.svc.load()                              # early return, before the gate
        finally:
            engine.alive = lambda: False


class ConfWiring(unittest.TestCase):
    """The seam E2E caught (v2, 11-30): a parsed conf key that never reaches the Service field is a
    silent no-op gate. This renders the key the way the live primary conf carries it and asserts the
    parsed namespace — the one cheap test that spans config -> args (server.py copies it verbatim)."""

    def test_conf_entry_renders_the_arg(self):
        import json, tempfile
        self.assertIn("window-hold-marker", MODEL_OPTIONS)     # the loader accepts it in a model entry
        d = tempfile.mkdtemp()
        p = Path(d) / "c.json"
        p.write_text(json.dumps({"version": CONFIG_VERSION,
                                 "models": [{"model": "m.basalt",
                                             "window-hold-marker": "/window-gate/background-review-defer"}]}))
        first = model_settings(build_parser(), ["--config", str(p)])[0]
        ns = first[0] if isinstance(first, tuple) else first     # one entry per model; tuple form carries the words
        self.assertEqual(ns.window_hold_marker, "/window-gate/background-review-defer")


if __name__ == "__main__":
    unittest.main()
