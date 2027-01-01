import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


class ScriptedClient(main.StubLLMClient):
    """Offline client: stub answers with per-schema overrides. Never uses a network."""

    def __init__(self, overrides=None, fail_on=()):
        self.overrides = overrides or {}
        self.fail_on = set(fail_on)
        self.calls = []

    async def complete(self, *, schema_name, **kw):
        self.calls.append((schema_name, kw["system"], kw["user"]))
        if schema_name in self.fail_on:
            raise ConnectionError("simulated outage")
        raw = json.loads(await super().complete(schema_name=schema_name, **kw))
        raw.update(self.overrides.get(schema_name, {}))
        return json.dumps(raw)


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    """Run a short simulation and return its runner."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    counter = iter(range(1000))

    def _run(*, ticks=3, n=6, seed=42, client=None, scheduler=None):
        monkeypatch.setattr(main, "make_llm_client", lambda: client or ScriptedClient())
        runner = main.SimulationRunner(
            db_url=f"sqlite:///{tmp_path}/{next(counter)}.db",
            max_ticks=ticks,
            n_agents=n,
            seed=seed,
            event_scheduler=scheduler,
        )
        asyncio.run(runner.run())
        return runner

    return _run
