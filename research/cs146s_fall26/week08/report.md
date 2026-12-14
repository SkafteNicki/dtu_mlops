# Week 8: Background Agents

Week 8 moves from "agent in my terminal" to "agent on infrastructure that does not sleep". Tuesday (Mihail Eric) sells
the case (async multi-task agents as the 2x+ efficiency step after tab-complete and synchronous agents), sketches the
components of a roll-your-own background agent platform, and ends with multi-agent patterns. Thursday's guest, Rajesh
Bhatia (Cloudflare), gives the more valuable talk: a concrete architecture ("Cloudflare OS v1") reduced to seven
principles, with a "six jobs the laptop did" framing, an alert-to-draft-MR pipeline, and a list of open problems. The
readings (Spotify, Stripe, Ramp, LangChain) are four industrial case studies that converge on the same design: sandboxed
environment, deterministic checks around a model loop, many triggers (Slack, tickets, CI), and a PR as the unit of
output.

Slide numbers: Tuesday = the 16-page PDF. Thursday = the numbering printed in the web deck footer (for example "10/29");
the PDF export has 35 pages because build steps are separate pages, so figure filenames use PDF page numbers (noted in
captions).

## Sessions

### Tue 11/10: Background agents, launching tasks asynchronously (Mihail Eric)

- **Why (slide 4).** Progression of coding-agent capability, with the lecturer's rough numbers: tab complete (2021) ~15%
  efficiency gain; synchronous single-task agents (2024) ~25-35%; background multi-task agents (2026+) "2x+". The unlock
  is spawning many concurrent tasks in asynchronous contexts, already familiar from agentic code review.
- **End of localhost (slide 5).** No "works on my machine" dependency setup, everything reproducible and controllable,
  testing on dedicated instances, "infinitely" parallelizable.
- **Roll your own platform (slide 6).** Definition: a system that takes a task, spins up a production-like dev
  environment, executes the full workflow end to end, and returns a PR. Required components: an ephemeral reproducible
  environment; access to the full codebase, services, build system, docs, code search, logs, metrics and often read-only
  production-derived data; build/lint/test/push handled implicitly. Claim: companies ship 1000+ PRs/week this way. Slide
  8 lists sandbox providers (Coder, Vercel Sandboxes, Daytona, E2B, Modal).
- **Architecture of a Slackbot (slide 9).** Example runtime ("HAL"): Slack mention starts a turn; an agent loop (reason,
  use tools, observe, repeat) with thread history, instructions and procedures as context; per-thread repo workspace
  plus durable memory; tool layer via MCP/CLI to GitHub, Linear, Notion and read-only Datadog/Postgres/PostHog; results
  published back to Slack. Operating boundaries box: scoped credentials, isolated code worktrees, human review for code
  changes.

![Slackbot architecture (slide 9)](figures/11-10-slide09.png) _A compact reference architecture: trigger, agent loop,
workspace, durable memory, tool layer, and explicit operating boundaries._

- **Multi-agent patterns (slides 11-14).** Agent teams versus subagents (slide 12): subagents report only to a main
  agent; teams share a task list and message each other. Example prompts: five teammates investigating competing
  hypotheses for a bug and trying to disprove each other "like a scientific debate"; three reviewers (security,
  performance, test coverage) on one PR. Generator-verifier (slide 13) fights context rot: planning, code, errors,
  testing in one context degrade, so a second agent verifies. "Primary model with smart friend" (slide 14): a cheap main
  model asks a stronger model for more context or answers when stuck.

![Subagents versus agent teams (slide 12)](figures/11-10-slide12.png) _Sharp contrast: subagents are a star topology
reporting upward; teams share a task list and talk laterally._

![Generator-verifier (slide 13)](figures/11-10-slide13.png) _Why a separate verifier helps: the single-context chain
accumulates errors ("context rot")._

![Primary model with smart friend (slide 14)](figures/11-10-slide14.png) _Escalation pattern: ask a stronger model only
when the main one needs more context._

- **Meta skills (slide 15).** Delegation and multi-threading; plan and scope before starting (decide task complexity
  first, "planning windows plus quick task windows"); code and plan reading, since "code review is the new bottleneck";
  scale the agent count iteratively.

### Thu 11/12: Guest, Rajesh Bhatia (Cloudflare), "Off the Laptop"

Source: the live web deck (29 slides) plus its PDF export. No transcript or recording was found; the deck has
speaker-facing text only.

- **Opening demo (slides 3-4).** Before class he asked a background agent in Slack to "find the flakiest test and fix
  its root cause, open a draft PR, ping me". It returned a draft PR: `checkout.test.js` failed 21 of 50 runs on main;
  root cause was one shared scratch folder wiped on every call; after the fix 50 of 50 passed and he independently ran
  20 runs with 0 failures. Framing: evidence in the report, draft PR not merged.
- **The shift (slide 6).** Assisted versus delegated: unit of work turn versus task; output diff versus PR with
  evidence; your role "in the loop" versus "on the loop"; scarce resource typing versus attention; when it fails you
  notice versus "nobody does, unless you design for it".
- **Context (slide 7).** 97% of Cloudflare R&D uses AI coding tools; 5,400 people in 90 days; 1M+ AI code reviews since
  March. "The bottleneck was the laptop."
- **The laptop did six jobs (slide 8).** Trigger (you press Enter), State (disk, scrollback), Compute (CPU), Identity
  (keys, cookies), Network (VPN), Supervision (your eyeballs). Every one has to be rebuilt as infrastructure.
- **Architecture (slides 10-16).** Cloudflare OS v1 (pilot April 2026, company-wide May): three ways in (browser, CLI,
  chat/webhooks/scheduler), one control plane, disposable hands. Unit of work is a workspace: one conversation, one
  sandbox, its own tools and memory. State = one Durable Object (SQLite) per workspace; compute = container running
  OpenCode plus dev servers, backed up to R2; identity = a user object plus an OAuth gateway holding tokens; network =
  egress proxy that adds credentials and logs every request; supervision = the agent plans, dispatches and checks, with
  all model calls through an AI gateway.

![Cloudflare OS v1 architecture (web slide 10)](figures/11-12-slide10.png) _The whole system on one page: routing,
workspace agent, user object, sandbox, egress proxy, OAuth gateway._

- **Seven principles (slides 11-20).** See nuggets below; the slides most worth reusing are the reconcile timeline
  (slide 14), keys-outside-sandbox (15), fleet inbox (17), and Code Mode (19).

![Check the world on every wake (web slide 14)](figures/11-12-slide20.png) _Idempotent orchestration: a late result from
a dead sandbox is history, not an instruction._

![Keep keys out of the sandbox (web slide 15)](figures/11-12-slide21.png) _The sandbox does a plain git push; a proxy
outside it adds the credential._

![Fleet inbox (web slide 17)](figures/11-12-slide23.png) _Interrupt design: needs-you, blocked, done, running; each ask
decidable in 30 seconds._

![Code Mode token comparison (web slide 19)](figures/11-12-slide25.png) _Numbers: 2,500 endpoints as tools is about
1.17M tokens, a 34-tool MCP server about 15K, search+execute about 1K._

- **Issue-to-PR pipeline (slide 22) and delegation transcript (slide 23).** Detect, understand, change, verify, hand
  back, human. Good delegation "sounds like": shows evidence ("failed 7 of 50 runs before, 0 of 200 after"), asks at
  scope boundaries, admits estimate errors ("4x the scope I quoted").

![Alert to draft MR pipeline (web slide 22)](figures/11-12-slide28.png) _Six-stage pipeline with the human as the last
stage, not an in-the-loop step._

- **v1 to v2 (slide 25) and takeaways (26-28).** v2 turns the harness into an "operating system": zero capabilities by
  default, gatekeeper Workers checking each capability, policy follows data, apps are Workers with their own SQLite.
  Other teams (Standard Agents) converged on the same needs: durable state per thread, self-wake alarms, survive
  deploys, untrusted code isolation. Open problems: verification without reading every line, interrupt policy,
  information-flow control, multiplayer authority, exactly-once side effects, self-healing environments. Closing line:
  "Background agents are a distributed-systems problem with a language model inside."

## Golden nuggets

1. **Reconcile on every wake (Cloudflare, slide 14).** Treat an agent run as a distributed system: on each wake, check
   actual state (did task 41 finish?) before acting, retry idempotently, and ignore results arriving from a replaced
   sandbox. "Events from a dead sandbox are history, not instructions."
2. **Keys never enter the sandbox (slides 15, 16).** Sandbox runs plain `git push`; an egress proxy outside the model's
   reach matches by host (`api.github.com`), checks the user's grant, injects the credential and logs it. Unknown hosts
   never get credentials. "Owning the sandbox gets you a sandbox, not your keys." Seven-step policy chain: request,
   intercept, classify, guard, decide, inject, audit.
3. **Enforce security outside the model.** "Assume the model will be tricked. Design so it doesn't matter."
4. **Make waiting free (slide 12).** Split a cheap durable "brain" (conversation, plan, events) from expensive
   disposable "hands" (repo, tools, dev server). Idle cost sets fleet size. Completion should wake the orchestrator via
   an event, "never a poll" (slide 20).
5. **Interrupt budget (slide 17).** Only ping for decisions and failures. "'I'm on step 4' isn't worth a ping." Every
   "needs you" must be decidable in 30 seconds; batch the rest. Fleet inbox states: needs you / blocked / done /
   running.
6. **Trust is earned in the transcript (slide 23).** Require agents to report evidence with numbers (7/50 failing
   before, 0/200 after), ask at scope boundaries, and flag estimate overruns. The demo shows the pattern: report the
   flakiness rate, the root cause, and that the PR is a draft.
7. **Code Mode beats tool catalogs (slide 19).** Expose a huge API as two tools (search, execute) and let the model
   write code that runs in an isolate: about 1K tokens versus about 15K for a 34-tool MCP server and about 1.17M for
   2,500 endpoints. Also returns only filtered results (6 stale MRs, not 400). Principle 7: "the cheapest token is the
   one you never spend"; turn repeated work into scripts.
8. **Stripe: interleave agent loops with deterministic steps.** Git operations, linters and tests are run as code, not
   left to the model; local lints run on each push in under 5 seconds ("shift feedback left"); CI runs at most two
   rounds because returns diminish. Rules are conditionally applied per subdirectory rather than loaded globally.
9. **Stripe: pre-warmed isolated devboxes, no permission prompts.** Devboxes spin up in about 10 seconds with code and
   services pre-loaded and no production or internet access, so runs need no human permission checks, and parallelism
   does not need git worktrees. A central MCP server ("Toolshed", 400+ tools) with curated subsets per agent; relevant
   MCP tools are run deterministically over links in the task before the agent starts, to hydrate context.
10. **Spotify: replace the migration script, keep the pipeline.** Keep targeting, PR creation, review and merge from the
    existing Fleet Management; replace the transformation code (once a 20,000-line Maven updater) with a prompt. Wrap
    the agent in a small internal CLI so agents and models can be swapped, with linting via local MCP, LLM-as-judge on
    the diff and MLflow traces. Reported 60-90% time saving on migrations and 1,500+ merged PRs.
11. **Ramp: verification is the product.** The agent gets the same proof tools as an engineer: tests, telemetry, feature
    flags, screenshots and live previews for UI work, so it can show the work (see readings; second-hand summary).
12. **Tuesday's rule of thumb.** Code review is the new bottleneck, so scale agent count iteratively and spend planning
    time sizing tasks before launching them.

## Readings and videos

**Spotify, "1,500+ PRs Later" (Honk part 1, Nov 2025).** Fetched in full. Fleet Management already produced about half
of Spotify's PRs since mid-2024 via deterministic source-to-source transforms; the new step replaces the transform with
an agent prompt. Worth keeping: the pluggable internal CLI wrapper, LLM-as-judge on diffs, the interactive "workflow
agent" in Slack/GitHub that gathers requirements into a prompt before handing off to the coding agent via MCP, and the
stated open challenges (predictability, safety, cost). Parts 2-4 (context engineering, feedback loops) are linked but
were not part of the assignment and were not read.

**Stripe, "Minions" (Feb 2026, part 1).** Fetched in full. Unattended one-shot agents, 1,000+ merged PRs per week with
no human-written code, started from Slack, CLI, web, ticket and flaky-test integrations. Forked Block's goose as the
loop, interleaving deterministic steps. See nuggets 8 and 9. Part 2 (implementation) not read.

**Ramp, "Why We Built Our Own Background Agent".** The page is a JavaScript app and the article body could not be
fetched (raw HTML, `.md`, archive and the site bundle yielded no text). Only secondary summaries were read (a search
result summary and an "internal agents" directory page), so details are unverified: agent called Inspect, built on
OpenCode, per-session Modal sandboxes restored from snapshots with repo images rebuilt about every 30 minutes and a warm
pool, integrations with Sentry, Datadog, LaunchDarkly, GitHub, Slack and Buildkite, PRs opened with the requesting
user's token with self-approval blocked, and reported share of merged PRs around 30% (Jan 2026 per one source), 60% or
75% per others (figures conflict). The headline idea is "close the loop on verification".

**LangChain, github.com/langchain-ai/open-swe.** Fetched the README. The repo has been renamed Robin and now describes
itself as an open-source "software factory" on Deep Agents/LangGraph: issues, Slack, Linear and PR conversations as
triggers; per-thread persistent Linux sandboxes; subagents; PR review that learns repo-specific preferences; scheduled
tasks; and a `/baby-sit` mode that monitors CI and reruns only evidence-backed flaky jobs. Its safety notes are candid
(approval prompts guard detected git pushes, not every shell or API write; use least-privilege credentials). I did not
read the linked original announcement or docs.

**Videos.** No videos were assigned. I did not find a public recording of Rajesh Bhatia's lecture; the deck says
"Recording soon". Not searched further, since the web deck and PDF give the full content.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent.** Little new. Borrow Tuesday slide 5 ("End of localhost") as motivation for moving from
  laptop to reproducible environment.
- **A2 Agent safety.** The strongest match. Borrow Thursday slides 15 and 16 (keys outside the sandbox, egress proxy,
  seven-step policy chain), the Stripe point that isolation (no prod, no internet) replaces permission prompts, and the
  Robin README caveats on approvals. Good source for a "threat model your sandbox" exercise.
- **A3 Parallel agents.** Tuesday slides 11-14 (teams versus subagents, generator-verifier, smart friend, "scale agent
  count iteratively"); Thursday fleet inbox (slide 17) and one-orchestrator-many-sessions (slide 20); Stripe's parallel
  minions during on-call.
- **A4 Reproducible skills.** Stripe's conditionally applied rules per subdirectory; Spotify's prompt-as-migration; Code
  Mode (turn repeat work into scripts). No SKILL.md files were shipped this week.
- **A5 Simple evaluations.** Thursday's "trust is earned in the transcript" evidence statements (X of 50 before, 0 of
  200 after) and the flaky-test demo as a concrete, checkable task; Spotify's LLM-as-judge on diffs.
- **A6 Agent review bot.** Tuesday slide 4 notes agentic code review as the existing example; Robin's review mode and
  `/baby-sit`; "code review is the new bottleneck" (slide 15).
- **A7 MCP servers.** Code Mode slide 19 (token cost of tool catalogs), Stripe Toolshed (central MCP server, curated
  subsets), Spotify exposing the agent itself over MCP.
- **A8 Agent-assisted deployment.** Thursday's exactly-once side effects and "approve push" fleet inbox entries as
  caution; Stripe's bounded CI rounds. Weak direct link.
- **A9 Always-on agents.** The best match with A2. Thursday principles 1-3 (make waiting free, reply where the work came
  from, reconcile on every wake), the alert-to-draft-MR pipeline (slide 22), schedulers as triggers, and Stripe's
  flaky-test-ticket trigger. A flaky test fix is a ready-made MLOps-flavoured demo.
- **A10 Autoresearch-style optimisation.** Weak. The generator-verifier loop (Tuesday slide 13) and "turn repeat work
  into code" are the only hooks.
- **A11 Reflecting on your agent use.** Assisted-versus-delegated table (Thursday slide 6), "on the loop" role shift,
  and the open-problems slide (34 in the PDF) as discussion prompts.

## Sources

- Syllabus: `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/syllabus.json` (element 7)
- Tuesday slides: `/tmp/tmsd/raw/week08/11-10-slides.pdf`
- Thursday web deck: <https://off-the-laptop.rajesh.workers.dev> (raw HTML saved as `/tmp/tmsd/raw/week08/guest.html`)
  and its PDF export <https://off-the-laptop.rajesh.workers.dev/off-the-laptop-slides.pdf>
  (`/tmp/tmsd/raw/week08/11-12-guest.pdf`)
- <https://engineering.atspotify.com/2025/11/spotifys-background-coding-agent-part-1>
- <https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents>
- <https://builders.ramp.com/post/why-we-built-our-background-agent> (body not accessible); secondary:
  <https://internal-agents.com/agents/ramp-inspect>, a web search summary,
  <https://joelclaw.com/cool/context-rich-sandboxes-beat-generic-coding-agents> (only fetched, not used for claims)
- <https://github.com/langchain-ai/open-swe> (README, now Robin)
- Local copies of readings: `/tmp/tmsd/raw/week08/readings/`
