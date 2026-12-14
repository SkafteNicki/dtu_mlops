# Week 2: Advanced Context Engineering

Week 2 has two lectures by Mihail Eric. The first (Tue 9/29) argues that "vibe coding" stops working on large,
unfamiliar codebases. It teaches a five-step spec-driven loop, RePPIT (Research, Propose, Plan, Implement, Test), built
from small slash-command skills. It also covers context hygiene (the "smart" versus "dumb" zone, when to compact or
clear) and a task-complexity taxonomy for choosing how much process to use. The second lecture (Thu 10/1) covers MCP
theory (host, client, server, tool, the M x N to M + N argument) and how to design MCP servers for agents: either
outcome-oriented tools, or a "search + execute" code-mode gateway. The readings back this up with data. LangWatch
measures the real cost of long contexts, Cloudflare gives an enterprise MCP reference architecture, and OpenSpec and
Superpowers are off-the-shelf versions of the RePPIT idea.

## Sessions

### Tue 9/29: Advanced prompting and agentic dev frameworks (RePPIT)

Sources: `9-29-slides.pdf` (18 slides), `9-29-transcript.txt`, and the skill prompts in `artifacts/`. The first ten
minutes are logistics (the OSS partner program on slide 2, and a Factory workshop).

- **Thesis (slides 4-6, transcript).** Vibe coding works up to a point. Real work means hundreds or thousands of files,
  and there the context window is the bottleneck. A 1M-token window is not 1M useful tokens. The goal is a reliable
  synchronous workflow that also lets you get up to speed quickly on an unfamiliar codebase.
- **RePPIT (slides 9-11).** Understand the codebase, propose solutions, plan the best one, implement, test. Eric says
  the order is not prescriptive; TDD fits by moving Test earlier.
- **Demo (slide 12).** He adds a spending-by-category trend line to a vibe-coded "Mint clone" (CSV upload, budgets,
  category charts). Each step is a skill whose artifact feeds the next.
  1. **Research** (`research-codebase`). It documents only what exists today and forbids suggestions. Output goes to
     `research/` with file:line references. Eric treats research as "compression", which agents do well, so he now
     checks it less than he used to. The step also builds the human's mental model of the code. It calls Context7 (an
     MCP server) for up-to-date third-party docs.
  2. **Propose** (`make-proposals`). It produces exactly two distinct proposals, each with an overview, key changes,
     trade-offs, validation and open questions. Eric compares this to choosing orthogonal principal components: two
     cover the solution space, and more give diminishing returns. The human picks one. He names this step and the plan,
     together with code review, as the most valuable human work.
  3. **Plan** (`plan` + `design_doc_template.md`). The template covers current context, functional and non-functional
     requirements, design decisions, technical design, and a mandatory "Files Changed" list with line numbers. It also
     has testing, observability and a "Future Considerations" section, which doubles as an explicit out-of-scope fence.
  4. **Implement** (`implement`). A one-line prompt. Modern agents (Cursor in the demo) open a browser, create synthetic
     CSVs and test the feature without being asked, so implementation and behavioural testing merge.
  5. **Test and review** (`review`). Unit, integration and smoke tests check the behavioural contract. Code review
     covers performance, readability and security as a red/yellow/green list (must-fix, recommended, consider). In
     production Eric would run 4-5 specialised review agents from a GitHub Action, plus a coordinator; the demo skill is
     a single-agent simplification.
- **Context hygiene (slide 13, Q&A).** The context window holds the system prompt, AGENTS.md/CLAUDE.md and the task
  context. Roughly the first half to three quarters of it are "smart" tokens; below that is the "dumb zone". Eric's
  advice:
  - Compact often. He cites the LangWatch study, which puts the practical compaction point around 250k-450k tokens.
  - Clear the context after choosing a proposal, so the rejected one doesn't confuse the agent.
  - Past a few hundred thousand tokens, write findings to a file and start fresh.
  - Use a strong model for research, proposals and planning, and lighter models for implementation and tests.
- **Best practices (slide 14).** Review specs very carefully. Break very large features into task lists, and after each
  item write the agent's work to an artifact that seeds the next item.
- **Task delegation taxonomy (slides 15-16).** There are four levels of process:
  1. Just prompt.
  2. Make a plan, then work the plan.
  3. Research, then plan, then implement phase by phase.
  4. Repeat research-then-plan N times, with many implementation sessions.

  Slide 16 plots task difficulty against "amount of compaction and context engineering". Copy changes and small fixes
  need only chat. Small features touching 3-5 files need a plan. Medium features need research plus a plan. Big
  refactors need repeated cycles. For very large work Eric splits it into stacked issues, with one agent per issue.

- **Other frameworks (slides 17-18).** Superpowers is an opinionated, TDD-based skill set with built-in parallelism.
  OpenSpec is lightweight and tracks changes against source-of-truth specs. In Eric's setup, specs live in Linear or git
  and design trade-offs go in `.notes/`. Reuse existing repo docs only if they are accurate, because stale docs are
  worse than none.

![Context window layout and the dumb zone (slide 13)](figures/9-29-slide13.png) _Always-loaded context (system prompt,
AGENTS.md) uses up "smart" tokens before the task even starts, so keep it small._

![Task delegation taxonomy (slide 16)](figures/9-29-slide16.png) _A usable rule for how much process (plan, research +
plan, repeated cycles) to apply as task difficulty grows._

### Thu 10/1: MCP, tool-calling and beyond

Sources: `10-1-slides.pdf` (17 slides), `10-1-transcript.txt`. The first part is logistics.

- **Why MCP (slides 4-8).** LLM knowledge is static, so live data has to be fed in. MCP is a standard way to expose
  tools to LLMs over JSON-RPC. It replaces M x N bespoke connectors with M + N, so auth, error handling and rate
  limiting aren't rebuilt for every pair.
- **Terminology and flow (slides 9-10).**
  - Host: the application, e.g. Cursor or Claude Desktop.
  - Client: a library inside the host, with one stateful session per server.
  - Server: a thin wrapper in front of a tool or API.
  - Tool: a callable function.

  The flow: the client calls `tools/list`, and the server returns each tool's name, summary and JSON schema. The host
  injects these into the context, the model emits a structured call, the server executes it, and the conversation
  resumes. Local servers use stdio and remote servers use streamable HTTP. Remote servers authenticate with OAuth tokens
  that expire.

- **Limits of naive MCP (Q&A).** All tool schemas are loaded by default. In one Claude Code trace, most of about 10k
  JSONL lines were tool schemas. The GitHub server exposed about 120-150 tools, and Cursor once capped the total at 88
  tools. The result is context bloat and a confused model.
- **Option 1: agent-ergonomic tools (slide 11).**
  - MCP is not a REST wrapper. Design tools around outcomes: `send_payment(user_email)`, not three chained calls that
    can each fail.
  - Use explicit typed arguments (Pydantic or annotations), not nested dicts or `*args/**kwargs`.
  - Docstrings and error messages are prompts. Use specific exception types, and prefix tool names with the service
    name.
  - In practice: start with many tools, read the agent traces, then consolidate (for example, three search tools become
    one `search_resource(resource=...)`).
- **Option 2: search + execute, "code mode" (slides 12-13).** A meta-server exposes only two tools. `search` runs
  generated code that filters the tool definitions, lexically or semantically. `execute` runs generated code that chains
  tools together, in a sandbox rather than through the LLM. The claimed saving is 90%+ of tokens, regardless of how many
  servers sit behind it. The Jira/Drive example on slide 13 comes from the Cloudflare post.
- **Skills (slides 14-17).** APIs: you call them and handle auth and retries yourself. MCP: tool definitions for the
  agent runtime. Skills: reusable procedures that orchestrate tools. Skills get their own lecture next week, and MCP
  gateways are teased for later.

![MCP with a shared protocol (slide 8)](figures/10-1-slide08.png) _The M x N to M + N argument in one picture._

![MCP request flow (slide 10)](figures/10-1-slide10.png) _The five-step flow (query, tools/list, model picks tool and
parameters, server call, response). Good for an MCP intro._

![Code mode example (slide 13)](figures/10-1-slide13.png) _Two generated code blocks (search, then execute) replace
dozens of tool schemas loaded into context._

## Golden nuggets

1. **The research step only describes.** Its contract is "only document what exists today; no suggestions", written to
   `research/` with file:line references. That gives the next step compact, checkable context
   (`artifacts/research-codebase/SKILL.md`).
2. **Force exactly two proposals.** Two orthogonal approaches, and the human chooses
   (`artifacts/make-proposals/SKILL.md`).
3. **Use a fixed design-doc template.** It must include "Files Changed (with line numbers)", and its "Future
   Considerations" section works as an explicit list of what the agent must not touch
   (`artifacts/plan/design_doc_template.md`).
4. **Clear the context after choosing a proposal.** Save the decision to a file and start fresh, so the rejected option
   can't blur what is being implemented.
5. **Compaction numbers (LangWatch, 2,451 sessions).**
   - Each doubling of context costs about 6x (a power law with exponent 2.55).
   - The cost-optimal compaction point is about 220k tokens, with 250k-450k as the practical range.
   - Compacting 90k tokens too early costs 1.79x the optimum; compacting 96k too late costs only 1.10x.
   - Only about 2.5% of a 600k+ window was actually used, compared with about 47% below 50k.
   - User corrections are 2.37x more frequent right after compaction (41.9% vs 17.7%), so compaction is not free.
6. **Subagents are cheap only if they start fresh.** A fresh subagent starts at around 30k tokens. A forked subagent
   inherits the parent's whole context (523k and 304k tokens in the incident described). In that incident, 82% of a
   2.25B-token day came from subagents. Give subagents a narrow brief and a step limit.
7. **Match the amount of process to task difficulty** (slide 16): chat, then plan, then research + plan + phased
   implementation, then repeated cycles with stacked issues.
8. **MCP tool design rules.** Design for outcomes, type every argument, treat docstrings and errors as prompts, use
   specific exceptions, prefix names with the service, and consolidate tools after reading traces.
9. **Code mode cuts tool-definition tokens by about 94%, and the cost stays flat.** Cloudflare: 52 tools took about
   9,400 tokens, while the 2 portal tools take about 600, and that doesn't grow as servers are added. The Cloudflare MCP
   server for Cloudflare's own API reports a 99.9% reduction.
10. **At scale, governed remote MCP beats local servers.** Cloudflare calls local servers a supply-chain and
    administration liability. Their setup uses:
    - a monorepo template with writes denied by default, audit logging, and SSO via Cloudflare Access;
    - portals that show each group only the tools it is allowed to use;
    - shadow-MCP detection, by matching JSON-RPC request bodies containing `"method": "tools/call"`.
11. **Be skeptical of existing docs.** Reuse repo docs only if someone maintains them; otherwise let the agent rebuild
    its understanding from the code.
12. **Human work shifts to specifying and verifying behaviour.** That means writing unit, integration and smoke tests,
    plus having an agent drive the real app (through a built-in browser or the Playwright MCP).

## Readings and videos

**The Context Tax: When to Compact (LangWatch, Aug 2026).** Read in full. A study of the author's own Claude Code
traces: 287,748 API calls, 873 compactions over 162 days. It shows cost growing as a power law, the amount of useful
context staying flat as windows grow, and a quality drop after compaction. Its practical output is a threshold table by
kind of work (driving a PR 200-250k, research 250-300k, QA and dogfooding 250-350k, building and code understanding
300-450k), plus a recommendation to keep a 30-60k tail of recent context verbatim through compaction. Caveats: the data
comes from one user, and the correction metric is observational, so treat the numbers as a starting point. Its tracing
setup (`npx langwatch claude`) is useful for teaching students to measure their own agent use.

**OpenSpec (openspec.dev).** Landing page only; the docs pages were not read. A spec framework that works with many
agents. Its commands are `/openspec-explore`, `/openspec-propose` (which writes `proposal.md`, `specs/`, `design.md` and
`tasks.md`), `/openspec-apply-change`, `/openspec-verify-change` and `/openspec-archive-change`. Worth keeping: specs
live in the repo, and a verify step checks the implementation against the spec.

**Superpowers (github.com/obra/superpowers).** README read. It enforces a sequence of skills:

1. brainstorming;
2. writing plans, as tasks with exact file paths and verification steps;
3. working in git worktrees;
4. subagent-driven development, with a fresh subagent and a review for each task;
5. TDD (red, green, refactor), deleting any code written before its test;
6. code review by severity;
7. finishing the branch.

Its philosophy includes "evidence over claims", and changes to its skills are validated with an eval harness. The
lecture's "300k stars" figure was not checked.

**Enterprise MCP (Cloudflare, Apr 2026).** Read in full. It describes:

- a central MCP platform with a server template;
- remote servers behind Cloudflare Access (OAuth);
- MCP server portals that handle discovery, per-group tool exposure, DLP and logging;
- Code Mode for portals (`?codemode=search_and_execute`);
- AI Gateway for cost limits;
- Gateway rules that detect shadow MCP servers.

No videos were assigned this week and there was no guest lecture.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent.** Slide 13 plus the LangWatch thresholds can form a "context budget" section, including
  the rule to clear the context after a decision. The MCP intro (slides 8-10) fits a step where students add their first
  MCP server.
- **A2 Agent safety.** Cloudflare's practices: remote-only servers, writes denied by default, audit logs, DLP and
  shadow-MCP detection. Eric's rule that "AI slop gets a 0" is a ready-made contribution policy.
- **A3 Parallel agents.** Superpowers' fresh subagent per task with a review after each, the LangWatch incident where
  forked subagents ran up costs, and Eric's "stacked issues, one agent per issue".
- **A4 Creating good reproducible skills.** The strongest fit. `artifacts/` contains RePPIT as six small skills. They:
  - set `disable-model-invocation: true`, so they run only as manual slash commands;
  - in `plan`, reference a template file (progressive disclosure);
  - show three styles: a behaviour contract (research), output templates (proposals, review) and a one-line skill
    (implement).

  The API vs MCP vs Skills comparison on slides 15-17 fits here as well.

- **A5 Simple evaluations.** Superpowers' rule that skill changes need an eval harness, versus Eric admitting his skill
  was only "A/B tested qualitatively" over a year. LangWatch's tool-error and user-correction rates are cheap proxy
  metrics.
- **A6 Agent review bot.** `artifacts/review/SKILL.md` (a red/yellow/green list built from `git diff`), and the
  multi-agent GitHub Action design (specialised reviewers plus a coordinator).
- **A7 MCP servers.** Slides 8-13 plus the transcript give a full module outline: theory, stdio vs HTTP transport,
  outcome-oriented typed tools, docstrings and errors as prompts, naming, consolidating tools based on traces, and code
  mode. The Cloudflare post covers deploying servers under central control.
- **A8 Agent-assisted deployment.** The design-doc template's rollout, observability and security sections map onto a
  deployment plan, and OpenSpec's verify step can be reused. Little else this week is deployment-specific.
- **A9 Always-on agents.** Weak link. The LangWatch cost model (10-hour forked workers) is a cautionary example for
  setting budget limits.
- **A10 Autoresearch-style optimisation.** The loop of research, two proposals, choose, validate is a template for one
  optimisation iteration.
- **A11 Reflecting on your agent use.** LangWatch's method (trace your own sessions, measure cost and corrections) suits
  a reflection exercise. Eric's view that the human's value lies in intent, architecture and review is a good discussion
  prompt.

## Sources

- `research/cs146s_fall26/syllabus.json` (element 1)
- Course material: `9-29-slides.pdf`, `10-1-slides.pdf`, `9-29-transcript.txt`, `10-1-transcript.txt` (from
  themodernsoftware.dev); skill folder copied to `artifacts/`
- <https://langwatch.ai/blog/context-tax-when-to-compact>
- <https://openspec.dev>
- <https://github.com/obra/superpowers>
- <https://blog.cloudflare.com/enterprise-mcp>
