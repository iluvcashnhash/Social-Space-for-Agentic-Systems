# Experiment design

Status: proposed. Nothing in this document is a result.

## Question and hypotheses

**Main question.** Does ranking a feed by similarity and vividness change agents' time
use, fatigue and self-perception, compared with a random feed?

- **H1 (feed).** Gamma agents spend more hours on media than beta agents before tick 50.
- **H2 (income).** Beta agents work fewer hours than alpha agents.
- **H3 (offer).** Among indebted gamma agents, acceptance of the debt-relief offer rises
  with the size of the debt relative to living costs.

Each can fail. H1 fails if the difference between worlds is no larger than the
difference between repeated runs of the same world.

H1 is deliberately about behaviour. Polarisation cannot be tested yet, because agents'
views do not respond to what they read (see Next stage).

## Conditions

| | Alpha | Beta | Gamma |
|---|---|---|---|
| Basic income and tax | off | on | on |
| Feed | random | random | ranked |
| Offer at tick 50 | no | no | yes |

- **Alpha against beta** isolates basic income.
- **Beta against gamma, ticks 0-49,** isolates ranking.
- **After tick 50** gamma differs from beta in two ways, so that comparison cannot
  separate the offer from the feed. H3 is tested within gamma only.

There is no world with ranking and no basic income, so the interaction between the two
cannot be estimated. A fourth world would fix this.

### Rules that keep the comparison fair

1. All worlds start from the same cloned agents.
2. Prompts have the same form in every world. Only the posts and their order differ.
   Ranking scores are never shown to agents.
3. The offer states its terms and does not suggest which answer is admirable.
4. Agent ids, traits and feed shuffles derive from the seed. Model sampling does not,
   so runs with a real model would not repeat exactly.

## Model

**Cash, per agent per tick**

```
cash += wage × labour + basic_income − living_cost − spending × (1 + tax_rate)
```

- Basic income is 110% of the average living cost.
- The tax rate is set from earlier sales to cover basic income and capped at 60%.
  Any shortfall is new money, logged as `emission_deficit`.

**Goods**

- Each hour of labour adds stock for the next tick; sales remove it.
- When a good runs short, all buyers are cut by the same proportion and keep the money.
- Prices move at most 10% per tick towards balance between demand and stock.
- If labour falls below 20% of available hours, automation adds supply.

**Fatigue**

```
load += 0.03 × information + 0.015 × (labour + creation) − 0.05 × rest × load
```

Recovery is proportional to load, so steady habits settle at a steady level: about 0.4
for eight hours of work and eight of rest. Above a personal threshold an agent is burnt
out and cannot post to the next feed. Load and debt raise the model's sampling
temperature.

**Parameters are illustrative.** They were chosen so that choices have visible
consequences, not fitted to data.

## Metrics

| Metric | Source | Note |
|---|---|---|
| Hours by activity | agents' decisions | primary outcome for H1 and H2 |
| Load, burnout rate | computed | follows mechanically from hours and information |
| Self-rated authenticity, immersion | agents' reflections | the model's own numbers; weak evidence |
| Cash, prices, tax, new money | computed | describes the economy |
| Offer acceptance | agents' decisions | outcome for H3 |

Tick metrics describe the end of the tick. Agents whose calls failed are left out and
counted in `frozen_agents`; if every agent in a world fails, the run stops.

The fall in authenticity after accepting the offer is **written into the code** as a
fixed penalty. It must never be reported as a finding.

## Analysis plan

- The unit of analysis is a **run**, not an agent: agents in one world share prices and
  a feed, so they are not independent.
- Use at least 5-10 seeds per condition and compare worlds within each seed.
- Report effect sizes with intervals across seeds.
- Compare against a baseline without a language model, in which agents follow simple
  rules. If it shows the same pattern, the model adds nothing to the explanation.
- Repeat with a second model and reworded prompts before drawing any conclusion.

## Limitations

**Validity**

- Model answers reflect training data and prompt wording. They are not evidence about
  people.
- Identity prompts state strong political views, so some differences between archetypes
  are instructed rather than emergent.
- The system prompt tells agents to distrust opposing information, in every world.
  This builds in confirmation bias and could mask or inflate a feed effect.
- Seed post ids such as `post_left_viral_02` reveal the post's leaning.

**Model**

- Wages are fixed and paid from outside the system. There are no firms, so money is not
  conserved.
- Living costs do not follow prices.
- `dopamine_baseline`, attention decay and reward prediction error are defined but
  affect nothing. The collaborative-filtering term is a constant.
- Posts an agent reports reading, and its written reflection, are not stored.

**Operation**

- Interrupted runs cannot be resumed.
- PostgreSQL is supported in code but is not covered by the tests.

## Next stage: an actual social space

In order of dependence; none of this is built.

1. **Posts with text.** Agents who create write a short post, and feeds show it.
2. **Memory.** Each agent keeps a short summary of recent days.
3. **Contact.** Replies and follows, giving a network and a real collaborative signal.
4. **Changing views.** Views move by a small, bounded step based on what was read. The
   rule must be explicit and tested without a language model first, or the experiment
   would only measure its own formula.
5. **New question.** With these in place: does ranking increase the spread of views
   over time, compared with a random feed?

Until step 4 exists, the project should make no claim about polarisation or echo
chambers.
