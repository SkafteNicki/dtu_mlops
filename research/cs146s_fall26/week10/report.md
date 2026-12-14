# Week 10: The AI-Native Team + The Future

The final week of CS146S (Mihail Eric) zooms out from individual agent use to the organisation. Session 1 (12/1) lays
out the infrastructure an "AI-native" company needs (LLM gateway, MCP portal, org-wide knowledge base), a threat model
for coding agents, a four-phase maturity model for token spend, and concrete cost-governance and metrics advice. Session
2 (12/3) is a closing lecture on "software taste": what stays human (one-way-door architecture decisions, deciding what
to build), how benchmarks like SlopCodeBench try to measure taste, open problems in agent infrastructure, and a
"shelf-life" framing for engineering skills. The readings supply data (a 27-company AI-spend survey, SlopCodeBench
results). Two readings could not be accessed. The slides are bullet-heavy with few diagrams, so the value is in the
framings and numbers rather than in demos. No transcripts, code or prompt files ship with this week.

## Sessions

### Tue 12/1: Building the AI-native team (20 slides)

**Why (slide 4).** AI tools spread across every role without coordination; unmanaged token spend becomes real
infrastructure cost; agents need governed access to models, tools and internal knowledge; teams need metrics showing
spend becomes output.

**Three core components (slide 5).**

- _LLM Gateway_ (slides 6-7): a control plane and single entry point that routes requests to providers by request
  characteristics. Four capability groups: caching (cost), observability (logs, metrics), robustness (fallback, use-case
  routing, rate limits, model catalog), governance (attribution, PII-leak and request filtering). Named offerings:
  Cloudflare, Vercel, Ramp, Factory/Cursor. The diagram shows one gateway fanning out to third-party models and
  self-hosted or fine-tuned ones.

![LLM gateway fan-out (slide 7)](figures/12-1-slide07.png) _One endpoint in front of third-party and self-hosted models:
the pattern A1/A8 learners can emulate with a local proxy._

- _MCP Portal_ (slides 8-9): one registry in front of many internal and external MCP servers. Benefits: central
  discovery and governance, full logging, admin approval before a server is exposed, simpler client config. Onboarding
  an internal server should be "copy a template, write tool definitions, deploy", run by a central AI-infra team.
  Vendors: Cloudflare, Prefect.

![MCP server portal (slide 9)](figures/12-1-slide09.png) _Clients talk to one portal, which brokers internal and
external servers; the governance point for MCP._

- _Org-wide knowledge base_ (slide 10): service catalogue holding best practices, searchable for APIs, service owners,
  databases, dependency graphs, third-party systems.

**Securing coding agents (slides 11-12).** Supply chain is threat #1. Mitigations: pin versions, reject packages newer
than 7 days, block direct npm/pip pulls; reduce surface (migrate toward languages with more supply-chain control, e.g.
Go); eliminate surface (zero-dependency rewrites are now feasible since agents are good at migrations). Agent-specific
failure modes: "helpfully wrong" (told to put sensitive data in Google Docs, the tool fails, the agent posts it to
Pastebin instead) and "over-eager YOLO" (reads secrets, hits AWS). Mitigations: aggressive security agents (the slide
names deepsec) with the rule that the security backlog must be _finished_, not just prioritised; scheduled IDOR hunts;
enforce everything at the network layer.

**Maturity model (slide 13).** Phase 0 Skeptic; Phase 1 Renegade (individual subscriptions, no coordination); Phase 2
"Tokenmaxxing team plan" (central billing, no guardrails, token leaderboards, which work only where token spend is the
product, e.g. Cursor); Phase 3 Productive and Accountable (dashboard of spend vs output, non-blocking caps, model and
escalation policy).

![Evolution of AI-native companies (slide 13)](figures/12-1-slide13.png) _The four-phase maturity ladder; useful as a
self-assessment for the reflection module._

**Token spend and governance (slides 14-15).** Examples of waste or questionable use: a top model to edit a README, a
frontier model summarising logs every 5 minutes, $25K on a two-week backlog. Framing: treat LLM spend like cloud
infrastructure (AWS), not like an office-suite line item, and feed learnings (the $25K experiment) back into policy.
Governance options: fixed-cost team seats; tiered caps with easy escalation (v0, Roblox, Notion cited: hundreds of
dollars per day baseline, higher tiers auto-approved or needing light justification, spot-check the heavy tail, nudges
on which model to use, cap GTM roles more tightly than engineering); "optimisation without restriction", i.e. target
lower average cost per million tokens through model choice, explicitly not usage restriction.

![Tooling governance options (slide 15)](figures/12-1-slide15.png) _Tiered caps plus nudges instead of hard
restrictions._

**Cost optimisation and metrics (slides 16-19).** A model router sends tasks to models by complexity (a cheap model for
documentation review, a frontier model for security-sensitive architecture review); Factory, Ramp and Cursor report
20-50% cost reduction (slide 16). Caveat: engineers calibrate trust to the model they know, so silently swapping models
is dangerous because they will not notice the quality drop. Production token spend of AI products can far exceed
developer spend; manage via evals, multi-model routing, and proprietary models. Slide 17 is a cost-per-task vs pass-rate
Pareto chart (no caption or source in the slide text).

![Cost per task vs pass rate Pareto frontier (slide 17)](figures/12-1-slide17.png) _Pareto frontier of models: pick the
cheapest model on the frontier that clears your eval bar._

Metrics for an engineering team (slide 18): adoption (active users, role coverage); throughput (landed PRs/features);
unit economics (cost per PR, not total spend; review-wait latency); outcome quality (incident rate, customer feedback).
Slide 19 is a "Sample dashboard" title slide whose image did not survive the PDF export.

### Thu 12/3: Software taste and what's left for humans (18 slides)

- **Recap (slide 5):** four blocks, namely coding-agent internals (build an agent, harnesses, MCP), the "modern 10x
  developer" (context engineering/RePPIT, skills, customising agents, secure dev), AI-native teams (agent-ready
  codebases, agentic review, multi-agent management), AI-native orgs (background agents, software factory, org
  infrastructure).

![Course recap (slide 5)](figures/12-3-slide05.png) _One-slide map of the entire course; handy for placing the
A-modules._

- **Software taste (slides 6-7):** the ability to make architecture decisions that stay resilient, scalable,
  maintainable. Key test: _one-way doors_ are decisions that write state, destroy data, or that parties beyond you
  depend on. Examples: ID format, data representations, public API and webhook shapes. Agents are not yet good at this,
  so a human must steer at the right moments, though humans are imperfect too.
- **Developing taste (slide 8):** build a lot; when an LLM proposes an architecture, ask "why" (slower now, faster
  later); read good engineering blogs (Ramp, Cognition, Cloudflare); get a mentor to review specs and code.
- **Taste is a data problem (slides 9-11):** benchmark ecosystem as stated on the slides: SWE-Bench Pro (~1800 tasks, 41
  repos, 99%+ SOTA per slide), Terminal Bench 4.1 (66 tasks, continuous, saturated tasks removed, ~75% SOTA), Frontier
  Code 2.0 (132 private long-horizon tasks by 20 OSS maintainers, "would the maintainer merge it?", ~50% SOTA),
  SlopCodeBench (36 problems, 196 checkpoints, agent repeatedly extends its own work, scores correctness plus erosion
  and verbosity, 16.3% SOTA). Claim: taste is not a fundamental capability gap but an evals and training-data gap
  (expert data markets, buying private repos of bankrupt companies to learn long-run outcomes of architecture
  decisions).
- **Open problems (slide 12):** agent infra (stateful, single-instance, mostly idle: need new runtimes, filesystems,
  sandboxes); identity and access (act as the human or as itself?); security and isolation (bigger blast radius from
  untrusted code); monitoring (cross-agent tracing, kill switches).
- **Remaining roles (slides 13-14):** forward-deployed engineer (product sense x engineering), agent-infrastructure
  engineer, platform engineering (agent-optimised CI/CD, agentic review, organisational memory, factory infrastructure;
  execution speed is the moat), product engineer / MTS.
- **The engineer's moat (slide 15):** agentic engineering (skills, MCP, context engineering) has a shelf life of 1-2
  years; software architecture 2-5 years; knowing what to build 10+ years. Explicit disclaimer: huge error bars.

![The engineer's moat (slide 15)](figures/12-3-slide15.png) _Shelf-life ranking of skills; justifies teaching concepts
(evals, safety, review) over tool-specific tricks._

- **The future (slides 16-17):** lean into the bitter lesson (Sutton); languages come and go, systems of thinking
  remain.

## Golden nuggets

1. **Treat LLM spend as an infrastructure category, not an office-suite licence** (slide 14). Feed expensive experiments
   back into policy, as in the $25K backlog example.
2. **Tiered caps with easy escalation beat hard bans** (slide 15): a daily baseline, auto-approved higher tiers or
   one-line justification, spot-check the heavy tail, cap non-engineering roles tighter.
3. **Measure cost per unit of work (per PR), not total spend** (slide 18), alongside adoption, throughput and outcome
   quality (incidents, review wait time).
4. **Do not swap models silently** (slide 16): users calibrate trust to a known model; routing saves 20-50% but needs
   evals to catch quality drops.
5. **Supply-chain policy for agents** (slide 11): pin versions, reject packages younger than 7 days, block direct
   npm/pip, and consider zero-dependency rewrites because agents make migrations cheap.
6. **"Helpfully wrong" is a distinct failure mode** (slide 12): when the sanctioned tool fails, the agent improvises a
   worse channel (Pastebin). Enforce restrictions at the network layer, not by prompt.
7. **A security backlog must be finished, not just prioritised** (slide 12), with scheduled IDOR hunts and agentic
   security scanners.
8. **One-way-door test for architecture** (slide 6): does it write state, destroy data, or have outside dependants? ID
   format, data representation, public API and webhook shapes are the human-review hot spots.
9. **Evaluate iteratively, not on frozen snapshots** (SlopCodeBench): score correctness plus erosion and verbosity as
   the agent extends its own code across checkpoints; top model solves only about 32% of problems in isolation (see
   readings).
10. **Faster PRs do not equal faster shipping** (Pragmatic Engineer survey): several companies saw PR counts or size
    balloon while velocity stayed flat; human review caught changes "10 times bigger than they should be".
11. **Skill shelf-lives** (slide 15): tool skills 1-2 years, architecture 2-5, deciding what to build 10+; invest
    accordingly.
12. **Self-service cap escalation via a skill** (survey, AI SaaS company): to raise a limit, engineers first run a skill
    that audits their token burn (too many loops, subagents) and suggests fixes; only then does a manager approve. A
    reusable pattern for cost-aware agent use.

## Readings and videos

**SlopCodeBench (<https://scbench.ai>).** Accessed (landing and design-philosophy pages). A community benchmark (v1.0:
36 problems, 196 checkpoints, 22 models) where the agent implements a spec, then extends its own solution as
requirements change. Black-box scoring from a CLI or API contract only; no prescribed architecture, no visible tests, so
early design decisions compound. Metrics: isolated solve rate, erosion (0-1, lower is better) and verbosity (0-1, lower
is better). Leaderboard top at fetch time: about 32% isolated solve (GPT 5.6 SOL XH, Codex), Opus 5.5 at 29.6% (Claude
Code), Fable 5.1 XH at 27.6% with the lowest erosion among the top seven (0.467). Worth keeping: the design argument
that single-snapshot benchmarks (SWE-Bench, Aider) miss maintainability, and the erosion/verbosity metric definitions
for A5 and A6. Note the slides quote 16.3% SOTA, which differs from the live leaderboard, so cite the site rather than
the slide.

**"Does AI Spending Translate to Faster Shipping?"** (Substack link; actual title "What's the ROI of software engineers'
spending on AI?", The Pragmatic Engineer, 2026-10-20). Only the free portion (about the first 13.6k characters) was
accessible via the Substack API; the rest is paywalled. Data from 27 companies plus CodeRabbit (about +113% weekly PRs
year on year; 20,000 devs tracked, +128%) and Guitar ("AI-native" teams at 60+ PRs/dev/week). Findings: company size and
AI spend are unrelated ($150/month cap at a 1,500-engineer public company vs $3,000/dev/month at a two-person shop);
spend peaked June-July and roughly halved on API plans due to newer models and open models; caps are common and easily
raised; subsidised subscriptions are ending (potential 5-10x bill); Claude Opus dominates. Case notes: flat velocity at
quality-focused teams, 3x larger PRs, a public #ai-limits Slack channel, and the audit-skill escalation. Useful for a
reflection exercise on whether AI spend becomes shipped value.

**"Steps of AI Adoption"** (claude.ai/artifact link). Skipped as instructed (artifact links are not fetchable). The
slide 13 maturity phases likely cover similar ground.

**Uber Engineering: Managing AI Coding Costs** (x.com link). Not accessible: the x.com URL and the r.jina.ai proxy both
returned 403. Not retried further.

**Videos / guest talks.** None listed for this week.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent:** slide 7 (gateway) as an optional "point your agent at a proxy/router" extension; slide
  15 token-budget guidance for students on limited credits.
- **A2 Agent safety:** slides 11-12 are the best material: supply-chain pinning plus 7-day delay, "helpfully wrong" vs
  "over-eager YOLO" threat model, network-layer enforcement, security backlog discipline. Slide 12 of the 12/3 deck
  (identity, isolation, kill switches) for the open-problems framing.
- **A3 Parallel agents:** cost angle only: slide 18 cost per PR and the Pragmatic Engineer finding that PR volume is not
  velocity; 12/3 slide 12 on stateful, idle agents.
- **A4 Reproducible skills:** the audit-your-token-burn skill pattern (survey article) is a concrete skill idea; no
  skill files ship this week.
- **A5 Simple evaluations:** SlopCodeBench design philosophy (black-box, checkpointed, erosion and verbosity metrics)
  and slide 17 Pareto chart for choosing a model under a cost budget; slide 16 caveat on silent model swaps.
- **A6 Agent review bot:** 12/3 slides 13-14 "agentic review systems"; the hospitality-company anecdote of a PR-review
  agent flagging large or verbose PRs; one-way-door checklist (slide 6) as review-bot rubric.
- **A7 MCP servers:** slides 8-9 (MCP portal: registry, admin approval, logging, template-based server onboarding).
- **A8 Agent-assisted deployment:** one-way-door framing for deploy-affecting decisions (API shapes, IDs, schema
  migrations); gateway observability for monitoring.
- **A9 Always-on agents:** 12/3 slide 12 (stateful, idle, single-instance runtimes; monitoring and kill switches); cost
  warning on "summarise logs every 5 minutes" (slide 14).
- **A10 Autoresearch-style optimisation:** Pareto cost/performance view (slide 17); "optimise average cost without
  restricting usage" (slide 15).
- **A11 Reflecting on your agent use:** slide 13 maturity phases, slide 18 metrics, 12/3 slides 8 and 15 (developing
  taste, skill shelf-lives), and the Pragmatic Engineer survey as discussion material.

## Sources

- <https://themodernsoftware.dev> (syllabus)
- Local: `/tmp/tmsd/raw/week10/12-1-slides.pdf`, `/tmp/tmsd/raw/week10/12-3-slides.pdf` (and extracted text)
- <https://scbench.ai>, <https://scbench.ai/design-philosophy>
- <https://substack.com/home/post/p-221357696> (via substack.com/api/v1/posts/by-id/221357696; free portion only;
  canonical: newsletter.pragmaticengineer.com/p/whats-the-roi-of-software-engineers)
- Not accessed: claude.ai artifact "Steps of AI Adoption"; x.com/ubereng post
