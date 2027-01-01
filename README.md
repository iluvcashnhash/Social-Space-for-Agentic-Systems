# Social Space for Agentic Systems

An architecture and experiment design for studying artificial societies: the same
population of LLM-driven agents is placed in three isolated worlds that differ only
in their economic and media rules.

> **Status: design and working scaffold. The full experiment has not been run.**
> This repository contains no findings about agent behaviour. Everything here can be
> run and tested offline, on a deterministic stub, with no API key and no cost.

## The question

Does an algorithmically ranked feed change how agents live, compared with a random
one, and does a basic income alter that effect?

| World | Basic income + tax | Feed | Scheduled event |
|-------|--------------------|------|-----------------|
| **Alpha** | off | random order | none |
| **Beta** | on | random order | none |
| **Gamma** | on | ranked for each agent | debt-relief offer at tick 50 |

Alpha and beta differ only in basic income; beta and gamma differ only in the feed
until tick 50. Every world starts from an identical cloned population.

The reasoning, metrics and open problems are in [docs/DESIGN.md](docs/DESIGN.md).

## How a tick works

```
load agents ─► prices, tax, basic income ─► build each agent's feed
                                                   │
      ┌────────────────────────────────────────────┘
      ▼
  consumption ─► economic decision ─► reflection      (one agent, three model calls)
      │
      ▼
sell goods, pay wages, collect tax ─► update fatigue ─► save state and metrics
```

The language model only makes the agent's choices. Prices, pay, tax, stock and fatigue
are computed by deterministic code, so an agent cannot invent them.

| Path | Role |
|------|------|
| `main.py` | Worlds, tick runner, offline stub and OpenAI adapter |
| `engine/economy.py` | Prices, tax, basic income, wages, stock, automation |
| `engine/algocracy.py` | The debt-relief offer ("Social Credit Protocol") |
| `hub/algorithmic_feed.py` | Feed ranking and fatigue |
| `llm/handlers.py` | Prompts, retries, response validation |
| `orchestration/simulation_loop.py` | Phase order, failure handling, metrics |
| `models/agent_state.py` | Validated agent state |
| `db/agent_repository.py` | SQLite / PostgreSQL storage |
| `scripts/` | Create a population, export results |

Prompts are in Russian.

## What works and what does not

| Working | Designed, not built |
|---------|---------------------|
| Three isolated worlds with a shared starting population | Posts with actual text |
| Wages, tax, basic income, finite stock, rationing | Replies, follows and other agent-to-agent contact |
| Ranked or random feed, described to agents identically | Memory of earlier days |
| Fatigue and burnout that follow from daily habits | Views that shift with what an agent reads |
| Seeded, repeatable offline runs | Repeated runs and statistical analysis |
| Strict response schemas, retries, isolated failures | Resuming an interrupted run |

Agents currently see post identifiers and a vividness score, not text. The "social
space" is therefore the next stage, not a present feature.

## Run it offline

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest
python main.py --db sqlite:///demo.db --ticks 5 --n 10 --seed 42
python -m scripts.export_results --db sqlite:///demo.db --out_dir ./results
```

With no `OPENAI_API_KEY`, every agent returns the same fixed answers. That exercises
the machinery; the numbers it produces mean nothing about behaviour.

**Setting `OPENAI_API_KEY` switches to the paid API.** A run makes
`agents × 3 worlds × 3 calls × ticks` requests: 300 agents for 100 ticks is 270,000,
before retries.

Use a new database for each run: restarting on an existing one begins again at tick 0
and overwrites its metrics.

### Options

| Flag | Variable | Default |
|------|----------|---------|
| `--db` | `DATABASE_URL` | none, required |
| `--ticks` | `CATHEDRAL_MAX_TICKS` | 20 |
| `--n` (agents per world) | `CATHEDRAL_N_AGENTS` | 50 |
| `--seed` | `CATHEDRAL_SEED` | 42 |
| | `OPENAI_API_KEY` | unset (offline stub) |
| | `CATHEDRAL_LLM_MODEL` | `gpt-4o-mini` |

The debt-relief offer needs more than 50 ticks and at least one agent in debt.

The export writes `macro_timeseries.csv`, `agents_final_tick<N>.csv` and
`compliance_report.csv`. `export_results.py` in the root is an older exporter tied to a
fixed database name; use the one in `scripts/`.

## License

MIT, see [LICENSE](LICENSE).
