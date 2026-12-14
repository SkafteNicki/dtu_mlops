# Week 5: Agent-Ready Codebases

Week 5 argues that most agent failures are environment failures, not model failures. In the Tuesday lecture (10/20),
Mihail Eric lists what a repo needs before an agent can work in it: tests, a hermetic build, consistent and documented
patterns, verifiable checks, and an AGENTS.md. He then moves on to background and parallel agents. Eno Reyes, CTO of
Factory, gave the Thursday guest lecture (10/22), built on one claim: "if you can verify it, an agent can solve it". He
backs it with arithmetic about how often and how fast checks run, and with Factory's "Agent Readiness" model of nine
pillars and five levels. The readings add concrete practice. Reyes's AI Engineer talk is about organisations that put
verification first. The Basis article describes how they restructured a monorepo around canonical context, localisation
and "default-no". Both lectures had slides but no transcripts. The video's captions were available, and the Basis
article was retrieved through r.jina.ai.

## Sessions

### Tue 10/20: Agent readiness in your repos (Mihail Eric, 15 slides)

- **Context story (slide 3).** The agent's context is a stack: system prompt, Memory.md, environment info, MCP tools,
  skills, a global AGENTS.md and a local AGENTS.md. The repo is one layer of what the agent sees.
- **Why (slide 5).** Much of an LLM's confusion comes from finishing a task in a messy or incomplete development
  environment. The goal is a repo that both a human and an agent can understand.
- **Humans work around gaps, agents break on them (slides 6-7).** Humans make up for gaps in the repo: weak tests with
  manual testing, stale docs by asking teammates, a missing linter by eyeballing, a flaky build by retrying, complex
  setup by asking colleagues. An agent fails on each of those gaps instead:
  - no tests: it can't verify correctness;
  - no standards: it can't stay consistent;
  - an unreliable build: it can't verify its changes;
  - no observability: it can't debug;
  - complex setup: it has no reproducible environment;
  - no security checks: it introduces vulnerabilities.

![What humans can work around (slide 6)](figures/10-20-slide06.png) _Pairs each human workaround with the gap it hides.
Useful as a readiness audit prompt._

![What breaks agents (slide 7)](figures/10-20-slide07.png) _The mirror image: each missing capability and the agent
failure it causes._

- **Checklist (slide 8).** Enough test coverage, a hermetic build, consistent and documented patterns with no outdated
  READMEs, verifiable checks, and an AGENTS.md-style playbook. Slide 9 lists what this makes possible: large migrations,
  multi-agent work, automated review, long-running verifiable tasks, and work on existing ("brownfield") code.

![Agent-ready checklist (slide 8)](figures/10-20-slide08.png) _The five-item checklist the rest of the week expands on._

- **Background coding agents (slides 11-15).**
  - A capability progression with rough efficiency gains: tab completion (2021, about 15%), synchronous single-task
    agents (2024, 25-35%), and background multi-task agents (2026 onwards, "2x+").
  - Background agents need the same checklist, plus isolated environments.
  - Isolation options are git worktrees (`git worktree add -b my-new-branch ../my-new-branch`) and orchestrators
    (Conductor, Cursor parallel agents, Claude Code swarms, or your own). The downsides are rigid UIs and shared
    resources that aren't isolated, such as databases and ports.
  - Cloud agents can be launched from a browser, from code review (Graphite, Claude, Devin Review), from Slack, from a
    phone, or from a Linear issue.
  - Slide 10 is a demo with no content in the deck.

### Thu 10/22: Eno Reyes, "If you can verify it, an agent can solve it" (30 slides)

- **Thesis (slides 3, 7-9).** When agents fail, people blame the model: "the model is dumb", "wait for the next model",
  "it doesn't get our codebase". Reyes says the cause is usually the environment. He compares it to people: human brains
  have barely changed in 300k years, but writing, weights and measures, bookkeeping, the experiment and the unit test
  each made things cheap to check. "We didn't get smarter. We got checkable."
- **Agents (slides 11-14).**
  - SWE-bench Verified scores rose from about 2% (Oct 2023, measured on the original, harder set) to 49%, 62%, 73%, 77%
    and 81% by Nov 2025 (vendor-reported).
  - Every benchmark ships with a grader, so "benchmarks are the most agent-ready codebases on Earth".
  - The agent loop is Read, Plan, Edit, Run, Check, Fix: "the model does the guessing, the environment does the
    checking."
- **Two knobs (slide 15).** A 2x2 grid of how precise the check is against how often you can run it:

  |                    | Frequent checks                               | Rare checks                                          |
  | ------------------ | --------------------------------------------- | ---------------------------------------------------- |
  | **Precise checks** | "Autopilot": a bug fix with a fast test suite | "Long shot": a huge migration tested once at the end |
  | **Fuzzy checks**   | "Coached": UI polish reviewed by a designer   | "Coin flip": "make the product better"               |

![Two knobs (slide 15)](figures/10-22-slide15.png) _Classifies tasks by how precise and how frequent the checks are.
Useful for deciding which tasks to give an agent._

- **Small checked steps (slide 16).** Take a 20-step task where each step succeeds 90% of the time. Checked only at the
  end, it succeeds 0.9^20 ≈ 12% of the time. With a check after every step and up to 3 retries, it succeeds (1 −
  0.1^3)^20 ≈ 98% of the time.

![Why small, checked steps win (slide 16)](figures/10-22-slide16.jpg) _The core quantitative argument for checking every
step and retrying._

- **Fast checks buy more attempts (slide 17).** Attempts per hour, if each attempt waits for its check:

  | Check           | Time   | Attempts per hour |
  | --------------- | ------ | ----------------- |
  | Pre-commit hook | 5 s    | 720               |
  | Local tests     | 1 min  | 60                |
  | CI              | 10 min | 6                 |
  | Code review     | 1 day  | fewer than 1      |

  A 5-second check allows 120x more attempts than a 10-minute one.

![Fast checks buy more tries (slide 17)](figures/10-22-slide17.png) _Shows why the speed of the feedback (hook, local
tests, CI, review) limits how autonomous an agent can be._

- **Readiness (slides 19-24).**
  - Common failures: no pre-commit hooks, setup that isn't documented (so environment variables get guessed), and build
    steps that only live in Slack.
  - Nine pillars: style and validation, build system, testing, documentation, dev environment, observability, security,
    task discovery, and product and experiments.
  - Five levels: Functional (code runs), Documented (written down), Standardized (enforced), Optimized (measured) and
    Autonomous (hands-off). Passing 80% of a level's criteria unlocks the next one.
  - CockroachDB is at level 4 and Express at level 2 ("popular is not the same as checkable").
  - Readiness compounds: better checks let agents do more, which frees time to reinvest in checks.
  - The "one afternoon" homework (slide 24):
    1. Write an AGENTS.md.
    2. Add a `.env.example`.
    3. Make one command run the tests.
    4. Write the failing test first and let the agent fix the bug.
    5. Lint and format on commit, for 5-second feedback.
    6. Run `/readiness-report` and fix the top gap.

![Nine pillars (slide 20)](figures/10-22-slide20.png) _The question each pillar asks of a repo. A ready-made audit
structure._

![Five readiness levels (slide 21)](figures/10-22-slide21.png) _A maturity ladder from "code runs" to "hands-off", where
each level is passed at 80% of its criteria._

![Homework (slide 24)](figures/10-22-slide24.png) _Six concrete afternoon tasks that apply directly to a course repo._

- **Beyond code (slides 25-28).** Domains differ in how cheap their work is to check. Math (proof checkers; AlphaProof
  used Lean), code, accounting and chip design are cheap to check. Law, medicine and taste are expensive. "Your job:
  build the checker."

## Golden nuggets

1. **Checking every step beats checking at the end.** 0.9^20 ≈ 12% with one final check, against about 98% with a check
   and up to 3 retries per step (slide 16). Break work into small steps, each with a check you can run.
2. **Check speed sets how many attempts an agent gets per hour.** A 5 s hook allows 720 attempts per hour, 1 min of
   local tests 60, 10 min of CI 6, and a 1-day review fewer than 1 (slide 17). Move checks earlier: into pre-commit, and
   into a single local test command.
3. **Classify tasks by how precise and how frequent their checks are (slide 15).** Autopilot tasks have fast, precise
   checks. Do not give an agent a "coin flip" task until you have created a check for it.
4. **Work up the levels in order.** There are five levels, and you pass one at 80% of its criteria (slide 21). Fix the
   lowest unmet level before chasing autonomy.
5. **Afternoon homework (slide 24).** AGENTS.md, `.env.example`, one test command, failing test first, lint on commit,
   readiness report. A ready-made exercise.
6. **The two lists, humans versus agents (slides 6-7), make an audit table.** For each human workaround, ask what the
   agent would do instead.
7. **A sloppy test beats no test (Reyes video, 11:26).** A mediocre test that passes on correct changes gets improved
   and imitated by later agents. "The more opinionated you get, the faster the cycle continues."
8. **Opinionated linters, and tests that fail on AI slop (video, 4:19-4:39).** Make the linter strict enough that agent
   output matches what a senior engineer would write, and write tests that fail on sloppy code and pass on good code.
9. **Invest in the environment, not in comparing tools (video, 7:07-7:28).** Spending 45 days comparing tools for a 10%
   difference on SWE-bench is worse than fixing the organisation's validation, which helps every tool.
10. **Basis: separate canon from records.** Every artifact is either a source of truth (AGENTS.md, skills, docs,
    docstrings) or a record of intent (specs, tickets, notes), never both. After three months they report 5x tokens per
    developer and 2.5x weekly commit velocity. The article itself notes these are activity metrics, not productivity.
11. **Basis's AGENTS.md rules.**
    - Give instructions, not descriptions ("SRC is where we put source code" is noise).
    - Put each piece of context in the most specific directory that owns it.
    - Use descriptive names instead of file paths.
    - Use plain text only.
    - Default to no: include only what most tasks need.
    - Keep the root file around 300 lines, arguing over every line, and move knowledge that spans folders into skills
      that load on demand.
12. **Basis keeps context fresh.** Every canonical file has an owner in its YAML frontmatter, enforced by CI. A daily
    scanner flags stale or contradictory files, and daily worker agents fix them. This only works because canonical
    files must agree with each other.

## Readings and videos

**Making Codebases Agent Ready (Eno Reyes, AI Engineer, 15:33).** Taken from the YouTube auto-captions only, because the
Gemini engine was rate-limited; no frames or diagrams from the video were checked.

- Software is the most verifiable domain: its truth is objective, checks are fast and scale, there is little noise, and
  the signal is continuous. That is why coding agents lead.
- Most companies lack validation because humans compensate for it. At 50-60% test coverage with flaky builds, agents
  break.
- Development becomes a cycle of specification, generation, verification and iteration.
- Reyes lists "eight pillars" in the talk; the slides have nine.
- Agents are getting better at search but won't invent validation criteria on their own.
- A fully autonomous loop from ticket to production in 1-2 hours is already feasible. What holds it back is the
  organisation's validation, not the agent.

Worth keeping: have a coding agent find the gaps and generate the missing tests and lint rules.

**Making Ergonomic Repositories (Basis, "Making Our Monorepo Ergonomic for Agents", May 2026).** Retrieved in full via
r.jina.ai. Its diagrams were not examined. The principles are canonicality, localisation, verifiability,
interoperability and default-no. The setup has six layers:

1. a root AGENTS.md of about 300 lines;
2. more than 100 nested AGENTS.md files;
3. skills in `.agents/skills/`;
4. sub-agent roles in `.agents/roles/`, including a verifier and a standards enforcer;
5. one unified MCP server for Linear, Slack, logs, analytics and the dev database;
6. pre-commit tests.

They rewrote the AGENTS.md files in about 20 folders, and agent-driven cleanup touched an estimated 20-30% of the
codebase across nine projects. A testing skill was evaluated for producing tests that were too verbose or too lazy. One
reader comment points out that token use is a cost and commit velocity is activity, not productivity.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent.** Use the slide 24 homework as the opening exercise (AGENTS.md, `.env.example`, one test
  command, lint on commit), together with the context stack on slide 3.
- **A2 Agent safety.** Slide 7 lists missing security checks as a failure mode. Also relevant: the security pillar ("is
  it safe to ship?") and Basis's pre-commit hooks for private keys, large files and merge conflicts.
- **A3 Parallel agents.** Slides 12-15 of the Tuesday deck: the worktree command, orchestrators, the warning about
  shared databases and ports, and cloud agents.
- **A4 Creating good reproducible skills.** Basis's AGENTS.md authoring rules, the advice to move knowledge spanning
  folders into skills, the testing skill they evaluated, and owner frontmatter checked in CI.
- **A5 Simple evaluations.**
  - The 20-step arithmetic (slide 16) and the attempts-per-hour table (slide 17).
  - Basis's point that a skill's wording needs evaluating for outputs that are too verbose or too lazy.
  - SWE-bench's grader (slide 12) as a minimal eval design.
- **A6 Agent review bot.** Eric says automated review requires the checklist first (slide 9). Basis's standards-enforcer
  and verifier sub-agent roles.
- **A7 MCP servers.** Basis's fifth layer (one unified MCP server for tickets, logs and the database), and slide 3,
  which places MCP tools in the context stack.
- **A8 Agent-assisted deployment.** Reyes's 1-2 hour ticket-to-production loop as a target, plus the "build system" and
  "observability" pillars.
- **A9 Always-on agents.** Cloud agents triggered from Slack or Linear (slide 14), and Basis's daily scanner and fix
  workers that maintain context.
- **A10 Autoresearch-style optimisation.** The check-precision and check-frequency knobs (slide 15) are the
  precondition: an experiment loop needs a fast, precise metric. See also the "product and experiments" pillar.
- **A11 Reflecting on your agent use.** The readiness levels (slide 21) as a self-assessment, and the critique of
  activity metrics in the Basis comments.

## Sources

- Course material: `10-20-slides.pdf` (15 slides) and `10-22-guest-slides.pdf` (30 slides), from themodernsoftware.dev
- <https://www.youtube.com/watch?v=ShuJ_CN6zr4> (captions through the watch skill's local engine, transcript only)
- <https://x.com/trybasis/status/2056881705269580023> (read through <https://r.jina.ai/>; full text not stored here)
- `research/cs146s_fall26/syllabus.json`
- Factory readiness reports referenced on slide 22: factory.ai/agent-readiness (not fetched)
