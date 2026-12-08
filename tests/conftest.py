"""Test setup for pytest: the tests must pass on a fresh clone, with no API keys, no .env and no network.

For every test this file:
  1. removes every HARMONY_* variable from the environment, so a developer's shell cannot change a result;
  2. sets GROQ_API_KEY and GEMINI_API_KEY to the dummy value "test-key" (no real key exists in a test);
  3. selects the fake provider (HARMONY_LLM_PROVIDER=fake), so a test that calls llm.complete() without
     choosing a provider can never reach a real one;
  4. points llm.py away from the real .env: the loader looks for ".env" next to the package folder, so
     llm.__file__ is moved into an empty temporary folder (the loader function itself is untouched, so the
     tests of the loader still run it for real against their own temporary .env files);
  5. refuses every network connection except to this computer (127.0.0.1, ::1, localhost, a Unix socket),
     which the web-server tests need.

Everything is undone after each test. A test that wants other settings sets them itself (patch.dict).
"""

from __future__ import annotations

import os
import socket

import pytest

_THIS_COMPUTER = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}


@pytest.fixture(autouse=True)
def hermetic_environment(monkeypatch, tmp_path):
    for name in [n for n in os.environ if n.startswith("HARMONY_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("HARMONY_LLM_PROVIDER", "fake")

    from harmony_memory import llm

    monkeypatch.setattr(llm, "__file__", str(tmp_path / "no_such_package" / "llm.py"))

    real_connect = socket.socket.connect

    def local_only_connect(self, address):
        if isinstance(address, tuple) and address and str(address[0]) not in _THIS_COMPUTER:
            raise RuntimeError(f"the tests may not use the network (tried to connect to {address[0]!r})")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only_connect)
    yield
