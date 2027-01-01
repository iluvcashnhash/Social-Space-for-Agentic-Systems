import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text

from conftest import ScriptedClient
from engine.algocracy import EventScheduler, Policy, ScheduledEvent
from scripts.init_world import generate_population

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ("alpha", "beta", "gamma")


def day(labor=8.0, creation=0.0, spectacle=8.0, rest=8.0, spending=25.0):
    return {"EconomicDecision": dict(
        labor=labor, creation=creation, spectacle=spectacle, rest=rest, spending=spending)}


def metrics(runner):
    with runner._engine.connect() as c:
        return [dict(r._mapping) for r in c.execute(text(
            "select * from tick_metrics order by world_id, tick"))]


def mean_cash(runner, world):
    agents = runner._repo.list_all(world_id=world)
    return sum(a.economics.cash_balance for a in agents) / len(agents)


def test_every_agent_advances_and_every_tick_is_logged(simulate):
    r = simulate(ticks=3, n=6)
    assert {a.tick for a in r._repo.list_all()} == {3}
    assert len(metrics(r)) == 3 * len(WORLDS)


def test_total_failure_aborts_instead_of_exiting_cleanly(simulate):
    with pytest.raises(RuntimeError, match="all 6 agents failed"):
        simulate(client=ScriptedClient(fail_on=["Reflection"]))


def test_labor_pays(simulate):
    idle = simulate(client=ScriptedClient(day(labor=0, spectacle=16)))
    busy = simulate(client=ScriptedClient(day(labor=12, spectacle=4)))
    for w in WORLDS:
        assert mean_cash(busy, w) > mean_cash(idle, w)


def test_cash_change_matches_wages_ubi_tax_and_spending(simulate):
    r = simulate(ticks=2)
    rows = {(m["world_id"], m["tick"]): json.loads(m["extra"]) for m in metrics(r)}
    survival = sum(a.economics.survival_cost for a in generate_population(6, seed=42))
    for w in WORLDS:
        a, b = rows[w, 0], rows[w, 1]
        expected = b["wages_paid"] + b["ubi_paid"] - b["tax_collected"] \
            - b["transaction_volume"] - survival
        assert 6 * (b["mean_cash_balance"] - a["mean_cash_balance"]) == pytest.approx(expected)
    assert rows["alpha", 1]["tax_collected"] == 0.0
    assert rows["beta", 1]["tax_collected"] > 0.0


def test_overwork_reaches_burnout(simulate):
    r = simulate(ticks=15, client=ScriptedClient(day(labor=18, spectacle=3, rest=3)))
    assert metrics(r)[-1]["burnout_rate"] == 1.0


def test_same_seed_reproduces_agents_and_prompts(simulate):
    a, b = ScriptedClient(), ScriptedClient()
    ra, rb = simulate(client=a), simulate(client=b)
    assert ra._repo.list_all() == rb._repo.list_all()
    assert sorted(a.calls) == sorted(b.calls)


def test_seed_is_stable_across_processes():
    # hash() of a str is salted per process, so an in-process check is not enough.
    code = (
        "import main,asyncio,tempfile,os,hashlib,logging\n"
        "logging.disable(50)\n"
        "d=tempfile.mkdtemp()\n"
        "r=main.SimulationRunner(db_url='sqlite:///'+d+'/x.db',max_ticks=1,n_agents=3,seed=7)\n"
        "asyncio.run(r.run())\n"
        "print([str(a.agent_id) for a in r._repo.list_all()],r._worlds['alpha'].rng.random())\n"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True,
            env={**os.environ, "OPENAI_API_KEY": "", "PYTHONHASHSEED": h},
        ).stdout
        for h in ("1", "2")
    }
    assert len(outs) == 1


def test_feed_prompt_has_same_form_in_every_world(simulate):
    client = ScriptedClient()
    simulate(ticks=1, client=client)
    prompts = [u for name, _, u in client.calls if name == "ConsumptionOutput"]
    shapes = {
        tuple("post" if l.startswith("  - id=") else l for l in p.splitlines())
        for p in prompts
    }
    assert len(shapes) == 1
    assert "score" not in prompts[0] and "близость" not in prompts[0]


def _credit_at(tick):
    return EventScheduler([ScheduledEvent(tick, "gamma", Policy.SOCIAL_CREDIT_PROTOCOL)])


def test_social_credit_offer_is_recorded_and_neutral(simulate):
    client = ScriptedClient({**day(labor=0, spectacle=16, spending=500),
                             "ComplianceDecision": {"accept": True}})
    r = simulate(client=client, scheduler=_credit_at(2))
    rows = r._repo.list_compliance()
    assert rows and all(x.world_id == "gamma" and x.accepted for x in rows)
    prompts = [s + u for name, s, u in client.calls if name == "ComplianceDecision"]
    assert not any(w in p for p in prompts
                   for w in ("сдача", "независимость", "сохранишь себя", "identity",
                             "capitulat", "Submission"))


def test_failed_compliance_call_does_not_end_the_run(simulate):
    client = ScriptedClient(day(labor=0, spectacle=16, spending=500),
                            fail_on=["ComplianceDecision"])
    r = simulate(ticks=3, client=client, scheduler=_credit_at(1))
    assert {a.tick for a in r._repo.list_all()} == {3}
    assert r._repo.list_compliance() == []
