# Week 9: The Software Factory

Week 9 of CS146S (Mihail Eric, Fall 2026) moves from single agents to the "software factory". This is a fleet of cloud
background agents that take work from issues, Slack, Sentry alerts or cron, work in isolated sandboxes, and return pull
requests. The pieces around the fleet are quality control (CI, scorers, an AI reviewer) and a feedback loop that turns
each escaped defect into a doc, skill, lint rule or tool. Humans go "on the loop" rather than "in the loop". They set
intent, judge risk, and govern the system. The readings are mostly Warp material plus the Ona/software-factory.dev
livestream series and the OpenInspect open-source background-agent framework. The Thursday guest was Michele Catasta
(President, Replit). There are no slides or transcript for that talk, so it is covered only through public write-ups.
The Tuesday deck is short (17 slides, many are titles or bullets), but its diagrams are useful.

## Sessions

### Tue 11/17: The Software Factory and self-improving software systems (Mihail Eric)

Slides: `/tmp/tmsd/raw/week09/11-17-slides.pdf`. There is no transcript.

- **Why** (slide 4). Coding agents are good enough that work can be orchestrated "with humans on the loop rather than in
  the loop". Most software work follows a predictable shape, so this is the next step after automation workflows.
- **Definition** (slide 5). Four parts:
  - a production line (cloud background agents that take work from anywhere, run in isolation, and return a PR);
  - quality control (CI, static analysis, tests and an AI reviewer applying one standard to every artifact, whoever or
    whatever produced it);
  - a feedback loop (a defect that gets through becomes a doc, skill, lint rule or tool, so the defect rate falls);
  - humans moving from execution to intent, judgment, governance and system design.
- **Prerequisites** (slide 6). Tool access, an isolated control plane, and "agent readiness" of the repo.
- **The loop** (slide 7). The cycle is: new idea or bug, triage, spec, implement, verify, ship, monitor. Humans review
  the spec, the code and the product at three points on the circle.

![Software factory loop (slide 7)](figures/11-17-slide07.png) _Humans sit on the loop at exactly three checkpoints
(spec, code, product), not in every step._

- **Anatomy** (slide 8). The factory is defined in code (skills, rules/AGENTS.md, automations config) and governs every
  stage. Triggers (Slack, Linear, GitHub issues, schedules, alerts) feed an orchestrator loop of Triage, Spec,
  Implement, Review and Verify. Each run gets an isolated sandbox with one agent per run, no production credentials, and
  isolation enforced through permissions. Verification combines AI judges, scorers, tests/CI and computer-use checks.
  Output is PR, merge, deploy, then a monitor stage whose observer agents open new issues that feed back into triage. A
  telemetry strip tracks cost per PR, cycle time and human touches per PR.

![Anatomy of a software factory (slide 8)](figures/11-17-slide08.png) _Best single diagram of the week: triggers,
orchestrator loop, sandbox, verification, ship, monitor, telemetry, and the feedback arrow back to triage._

- **Tasks in the factory** (slide 10). PR reviews, CI failures, merge conflicts, first-pass production incident
  investigation, and security vulnerabilities. Slide 9 is a very tall flowchart (a full blueprint) that is unreadable at
  slide size.
- **What humans do** (slide 11):
  - "worker to manager": plan synchronously, execute asynchronously;
  - review is routed by risk, and humans own security, data and payments;
  - an agent going off the rails is a signal to improve the factory, not just to fix the PR;
  - humans stay accountable for what ships.
- **Judges score every run** (slide 12). Every run goes through scorers: Tests/CI ("does it build and pass?"), Spec
  adherence (LLM judge against the spec), and custom checks such as redundant tests. The outcome is Pass (open the PR),
  Repeated failure (improve the factory), or Fail (veto, agent retries and course-corrects).

![Judges score every run (slide 12)](figures/11-17-slide12.png) _Three scorer types and three outcomes. "Repeated
failure" is the trigger for changing the factory itself._

- **Benchmark on your own history** (slide 13). Private benchmarks beat public ones. Replay your own past PRs in a
  hermetic replay across configs (model and harness) and compare quality and cost. The worked example: Adversarial
  review costs +140% and gives +7.5% quality, "so, probably not".

![Hermetic replay benchmark (slide 13)](figures/11-17-slide13.png) _Replay past PRs with known outcomes against two
configs and compare quality and cost._

- **Factory metrics** (slide 14). Cost per PR and cycle time, human touches per PR, and the share of merged PRs that
  went through the factory. Explicitly not lines of code or tokens.
- **Modes** (slide 15). "Frankenstein" stitches together existing tools (Claude automations, Devin and so on).
  Infrastructure-as-code means the whole factory is a versioned file in the repo that you can diff, review and roll back
  (Warp is the example).
- **Crawl, walk, run** (slide 16). Start with chores and repos that have good tests. Meet people in Slack, Linear and
  GitHub. Encourage use, don't require it. Risk tiers decide what still needs human review.

### Thu 11/19: Guest, Michele Catasta (President, Replit)

No slides or transcript were available. Public material on the same topic is secondhand only:

- His AI Engineer Code 2025 talk "The 3 Pillars of Autonomy" and ZenML summaries of it (see Sources).
- Definition: autonomy is the amount of useful work completed without the user making engineering decisions. A long
  runtime alone proves nothing.
- Replit says its agents broke the one-hour barrier with "Agent 3".
- Reported finding: over 30% of individual features were broken when the agent first wired them together. That is the
  argument for automated verification (static analysis, tests, API checks, browser testing, generated Playwright).
- Reported finding: most tasks fit within 200k tokens, so huge context windows are not needed for long runs.
- Later coverage of Replit "Missions" (agent swarms) quotes him warning that most multi-agent products lead to runaway
  token costs.

These are secondary summaries, and the numbers are Replit's own claims. I did not verify what was actually said on
11/19.

## Golden nuggets

1. **Define the factory as a versioned file.** Warp's example is a `factory.yaml` blueprint (stages with `worker`,
   `inputs`, `outputs`, `prompt`, `gates`, and `to:` routes with `when:` conditions) plus `workers/*.md`,
   `automations/*.md`, `skills/`, `scorers/` and `runners/`. Because it is code, a benchmark can `git` rehydrate both
   the code and the factory config at a point in time. See `artifacts/sdlc-factory.yaml`.
2. **Declare each stage's inputs, outputs and routing explicitly.** The routes are conditional, e.g. "spec when planning
   is requested or the work is large or ambiguous", "implement when the scope includes non-mobile changes". The worker
   never chooses the next stage ("Execute only the stage dispatched... do not choose the next stage"). The foreman does
   the routing.
3. **Use a different model for the reviewer than for the implementer, and make it adversarial.** The reviewer prompt
   says "Treat it as if written by a person you do not trust", it reviews against the spec first, it reports only to the
   foreman, it must not approve or merge, and its verdict is advisory (`artifacts/sdlc-reviewer-worker.md`). Slide 13
   also warns that adversarial review can cost +140% for +7.5% quality, so measure it.
4. **Humans gate at defined points, not everywhere.** Gates are spec-review (approve a committed spec revision),
   human-decision (a judgment call that changes the contract), and handoff-decision (revise, merge or cancel). A gate
   stays open until it gets an explicit answer ("A question or unrelated reply leaves the gate open"). The factory never
   approves a spec or merges a PR on a person's behalf.
5. **Never call something verified without evidence.** The handoff prompt says "Do not call failed or missing checks
   verified. Delivery is not merge evidence", and completion is only "verified merged". A PR closed without a merge does
   not count as completion.
6. **Scorers are cheap and sampled.** The example task-compliance scorer uses a small model (`claude-4-5-haiku`), three
   labels (compliant 1, partial 0.5, non_compliant 0), `samplingRate: 25`, `passingScore: 1`, and
   `selfImprovement: true`. The rule is to "judge scope from the issue text, not from the pull request's description of
   itself" (`artifacts/sdlc-task-compliance-scorer.md`).
7. **Benchmark on your own past runs, rarely.** WarpBench used 30 curated tasks (S/M/L/XL) replayed across five models.
   It took 3h46m and cost $2,130.57. Warp recommends running it only when new models arrive or when code, skills or MCPs
   change significantly. Result: cost per PR fell from about $80 to $30 with merge rate unchanged, and LLM-judge task
   compliance rose from 69% to 87%. The reasoning is that public benchmarks are saturated and leaked into training data.
   Note that the cheaper model matched quality, and this was found only because of the benchmark.
8. **Measure the factory with process metrics.** Use cost per PR, cycle time, human touches per PR, and share of merged
   PRs that came through the factory. Ona's public factory reports 688 PRs merged, 88% autonomous, 100% CI green, median
   PR-to-merge 4.9 minutes (the 4.9-minute figure is from its 10-day wrap-up of 375 PRs). Lines of code and tokens are
   rejected as metrics.
9. **Spec quality bounds output quality, and operations need more automation than building.** Ona's finale summarises it
   as "you don't build Memo, you build a factory to build Memo". It also found that the operations side (Sentry,
   incident response, shepherding PRs) needed more automations than the build side. Ona's 14-16 automations include
   Feature Planner, Builder, Bug Fixer, PR Reviewer, PR Shepherd, Verifiers and Incident Responder.
10. **Scoped skills.** Skills under `skills/` load for every worker. Skills under `workers/<name>/skills/` load only for
    that worker, e.g. testing-standards for the implementer. Per-worker `runner` (4 vCPU Linux, 8 vCPU Go build, macOS
    VM) and per-worker `model` (`auto-efficient` for triage, `auto-genius` for review) are set separately.
11. **Quality feedback file.** Ona's "quality.md self-improvement loop" and Warp's scorer `selfImprovement` flag both
    turn failures into updated instructions. This is the "feedback loop" from slide 5 in practice. Visual and
    interaction bugs still needed a human to point them out, while runtime errors were caught autonomously via Sentry.
12. **Rollout rule: crawl, walk, run.** Chores in well-tested repos first, risk tiers for review, and encourage rather
    than require.

## Readings and videos

**From Issue to Pull Request: A Warp Factory Example** (github.com/warpdotdev/warp-factory-examples; the path
`02-sdlc-issue-to-pr` now 404s, the current name is `examples/sdlc-issue-to-pr`). Fetched. An eight-stage blueprint
(intake, triage, spec, implement, mobile-build, review, handoff, completion) across Slack, Linear and GitHub, three
repos, a foreman plus triage/spec/implementer/mobile-build/reviewer workers, two scorers, and three runners. Worth
keeping: the stage/gate/route structure, per-worker model and runner, GitHub intake filters that AND a mention or
assignment with a routing label (`factory:<alias>`) so only labelled work triggers a run, and one repo per branch and
PR. The repo also has a large `warp-default-blueprint` and a `poteto-factory` with six scorers (Code Quality,
Efficiency, Procedure Compliance, Stage Transition Compliance, Task Compliance, Verbosity) that I did not read in full.

**The Software Factory** (software-factory.dev). Fetched. The Ona/AWS-adjacent livestream series that builds a
Notion-like app, "Memo", with zero human-written code. It is a 10-episode log of what worked, with a stack of Next.js,
Supabase, Sentry and Vercel. The most useful parts are the "in the loop to on the loop" framing, the two-loop automation
pattern with progressive risk escalation, and the "AI design reverts to generic patterns" lesson. The full episode
content is only summarised on the page, and I did not watch the videos.

**OpenInspect** (openinspect.dev, rebranded "Background Agents"). Fetched. An MIT-licensed, self-hostable
background-agent framework. The architecture is a control plane on Cloudflare Workers with Durable Objects (sessions,
WebSocket streaming, GitHub integration), a data plane of Modal sandboxes running the agents, and a Next.js web client.
It starts sessions from Slack, a Chrome extension, web VS Code or mobile. It supports multiplayer sessions, claims 30%
of PRs come from non-engineers, and takes about 8 seconds to a ready environment. The numbers are marketing claims.

**WarpBench: Evaluating Coding Agents** (warp.dev/factories/benchmarks/warpbench, Zach Lloyd, 2 Sep 2026). Fetched. The
source of nuggets 7 and 3's cost numbers; see above. The article is a vendor post, and the model names and savings are
the vendor's own results.

Not accessed: Catasta's 11/19 session itself (no recording, slides or transcript found). No YouTube readings this week,
so the `watch` skill was not used.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent.** Little direct overlap. The `repository-conventions` skill (branch names
  `factory/<id>-<slug>`, state the test command and result in the PR) is a compact example of a first AGENTS.md or skill
  (`artifacts/sdlc-repository-conventions-SKILL.md`).
- **A2 Agent safety.** Slide 8's "isolated sandbox, no prod credentials, isolation = permissions", slide 11's
  risk-routed review ("humans own security, data and payments"), and the gate rules (agents never approve specs or
  merge) are good teaching points. Borrow slides 8 and 11.
- **A3 Parallel agents.** OpenInspect's "unlimited concurrency, one sandbox per session" and the foreman/worker split.
  Catasta's later Missions swarm material (secondary only) warns about token cost.
- **A4 Creating good reproducible skills.** Scoped skills (global vs per-worker), the `SKILL.md` examples in the Warp
  repo, and the factory-as-code idea. Borrow `artifacts/sdlc-repository-conventions-SKILL.md` and the
  `poteto-factory/skills` folder.
- **A5 Simple evaluations.** The strongest match. Slide 12 (scorers and pass/repeated failure/fail), slide 13 (replay
  past PRs across configs), the three-label scorer with sampling, and WarpBench's numbers. Borrow
  `artifacts/sdlc-task-compliance-scorer.md` and slides 12 and 13. A student exercise could replay five past commits of
  their own MLOps project against two model configs and compare cost against quality.
- **A6 Agent review bot.** `artifacts/sdlc-reviewer-worker.md` is a ready adversarial reviewer prompt (reviews against
  the spec, different model from the implementer, findings with file and line, severity, impact and correction, advisory
  only). Also the "+140% cost for +7.5% quality" caution.
- **A7 MCP servers.** Weak. Only the note that benchmarks should be re-run when MCPs change.
- **A8 Agent-assisted deployment.** The ship and monitor stages and the "never claim verified without merge evidence"
  rule. Also the point that operations needed more automation than building. Deployment itself is not covered.
- **A9 Always-on agents.** Slide 8 (triggers: schedules, alerts, issues, Slack), the Warp example's weekly dependency
  audit and CI-failure triage automations (in the repo's `common-automations` example, not read in detail), and the Ona
  automations list. Borrow slides 8 and 10.
- **A10 Autoresearch-style optimisation.** Slide 5's feedback loop and the `selfImprovement` scorer flag, plus
  benchmark-driven model routing (cost per PR $80 to $30). This is the closest week-9 analogue of an
  optimise-against-a-metric loop.
- **A11 Reflecting on your agent use.** Slide 14 metrics (human touches per PR, cost per PR, not tokens or LOC) and
  slide 16 crawl-walk-run make a good self-assessment rubric.

## Sources

- `/tmp/tmsd/raw/week09/11-17-slides.pdf` (slides 1-17)
- <https://github.com/warpdotdev/warp-factory-examples/tree/main/examples/sdlc-issue-to-pr> (raw files in
  `/tmp/tmsd/raw/week09/readings/ex/`)
- <https://software-factory.dev>
- <https://openinspect.dev>
- <https://warp.dev/factories/benchmarks/warpbench>
- <https://ai.engineer/talks/the-3-pillars-of-autonomy-michele-catasta-replit>
- <https://www.zenml.io/llmops-database/autonomous-coding-agent-evolution-from-short-burst-to-extended-runtime-operations>
- <https://thenewstack.io/replit-missions-agent-swarms/>
- Local artifacts in `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/week09/artifacts/`
