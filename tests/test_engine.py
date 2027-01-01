import pytest

from engine.economy import EconomyConfig, settle_goods_market
from hub.algorithmic_feed import update_cognitive_load
from scripts.init_world import generate_population


def test_sales_deplete_stock_and_labor_refills_it():
    r = settle_goods_market(
        planned_spending=20.0, prices={"a": 1.0, "b": 2.0},
        stock={"a": 50.0, "b": 50.0}, labor_hours=3.0,
        config=EconomyConfig(output_per_labor_hour=2.0),
    )
    assert r.demand == {"a": 10.0, "b": 5.0}
    assert r.closing_stock == {"a": 46.0, "b": 51.0}
    assert r.fill_ratio == 1.0


def test_shortage_is_rationed_not_charged():
    r = settle_goods_market(
        planned_spending=20.0, prices={"a": 1.0, "b": 1.0},
        stock={"a": 5.0, "b": 50.0}, labor_hours=0.0,
    )
    assert r.closing_stock == {"a": 0.0, "b": 40.0}
    assert r.fill_ratio == pytest.approx(0.75)


def _steady_load(work, rest, info=1.5):
    agent = generate_population(1, seed=1)[0]
    for _ in range(200):
        u = update_cognitive_load(
            agent=agent, info_volume=info, work_hours=work, rest_hours=rest
        )
        agent.cognition.cognitive_load = u.new_cognitive_load
    return agent.cognition.cognitive_load


def test_cognitive_load_depends_on_habits_and_is_not_pinned_to_a_bound():
    assert 0.3 < _steady_load(work=8, rest=8) < 0.5
    assert _steady_load(work=18, rest=3) == 1.0
    assert _steady_load(work=4, rest=12) < _steady_load(work=8, rest=8)
