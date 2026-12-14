# Week 6: Agentic Code Review

Week 6 of CS146S (Fall 2026) covers AI-native code review. The Tuesday lecture (Mihail Eric, 10/27) is short and
framework-oriented: review is the new bottleneck, teams climb a maturity ladder from "human reads everything" to
multi-agent, risk-tiered review with a judge, and a good reviewer needs a different model than the author, real context,
execution-based verification, cost-aware model routing and evals built from past bugs. The three readings supply the
numbers and implementation detail: the Claude Code team's layered review and risk-based oversight (Addy Osmani's X
article), Cloudflare's CI-native coordinator + up to seven specialist reviewers, and Greptile's "how to build a code
review agent". The Thursday guest talk (Silas Alberti, Cognition) has no slides or transcript available and no public
write-up was found.

## Sessions

### Tue 10/27: Agentic code review, best practices and architectures (slides, 16 pages)

- **Why review** (slides 4-5): review finds bugs and builds a shared mental model in the team. It catches
  logic/correctness, readability, performance, security and "tribal knowledge" best practices.
- **Hierarchy of needs** (slide 6, source Blake Smith): Mental alignment > correct solution > design discussion > find
  bugs > style (bottom is most important). Implication: AI review should take over the lower tiers (style, bug finding)
  so humans can spend time on alignment and design.

![Code review hierarchy of needs (slide 6): shows what humans should keep and what to automate](figures/10-27-slide06.png)

- **Maturity ladder** (slide 7): Stage 0, human reviews everything (does not scale). Stage 1, a single review agent,
  better especially with an auto-fix loop, "but still leaves gains on the table". Stage 2, multi-agent risk-tiered
  review with self-improvement; engineering standards stored in a skill knowledge base. "Best practice many companies
  are converging on."
- **Layers, not one gate** (slide 8, from the Claude Code article): six layers (verification, required CI, AI review,
  security review, human approval, merge queue + flags) with fast rollback underneath. Each layer has holes; few bugs
  pass all of them.

![Layers, not one gate (slide 8): swiss-cheese model of review layers with rollback](figures/10-27-slide08.png)

- **Risk-routed pipeline** (slide 9): PR author owns the lifecycle; a PR Risk Analyzer routes to Auto-Approve (low risk)
  or Deep Code Review (line-by-line), then Review Outcome (comments/approvals/change requests) and an org-level "Code
  Review Memory" (agent skills, developer best practices) fed back to author and reviewers.

![Risk-based routing with review memory (slide 9)](figures/10-27-slide09.png)

- **Multi-agent review** (slide 10): PR fans out to Security, Architecture, Code Quality and Performance reviewers, then
  an Aggregate Judge.

![Specialist reviewers plus aggregate judge (slide 10)](figures/10-27-slide10.png)

- **Scoped prompt** (slide 11): the Cloudflare security reviewer prompt, "What to Flag" / "What NOT to Flag" (injection,
  auth bypass, hardcoded secrets, weak crypto, missing validation at trust boundaries vs. theoretical risks,
  defense-in-depth nags, unchanged code, "consider library X").

![Flag / do-not-flag prompt (slide 11): telling the model what to ignore controls noise](figures/10-27-slide11.png)

- **Design of an agentic reviewer** (slides 12-13): diversify the review model relative to the generation model ("model
  inverter"); thoughtful context; verify by spinning up a dev container to exercise code flows; cost efficiency by task
  (code context: cheap/fast; browser use: small/medium model with higher reasoning; deep bug analysis: frontier);
  evaluations from historical PRs with known bugs and detected incidents with reverts.
- **Tool options** (slide 14): general (Claude Code, Greptile, CodeRabbit, Devin); security (Vercel deepsec, Wiz,
  Semgrep).
- Logistics slide: assignment 5 due Sunday; Thursday lectures move to STLC 111.

### Thu 10/29: Guest Silas Alberti (Chief Research Officer, Cognition)

No slides or transcript were provided. A quick search found no public recording or write-up of his talk. Cognition's
related public material is the Devin Review blog (cognition.ai/blog/devin-review: groups related hunks, orders and
explains them) and "closing the agent loop: Devin autofixes review comments", which fits the lecture's "review +
auto-fix loop" (Stage 1). Not verified against the talk.

## Golden nuggets

1. **Make the author and the reviewer different models.** Greptile: Claude is ~2x as likely as GPT to introduce N+1
   errors and ~2x as likely to miss them in review; swapping the reviewer family raises bug catch rate ~10%. If several
   authoring models are in use, a router detects the author model and flips the reviewer (slide 12; Greptile).
2. **Write "What NOT to flag" lists.** Cloudflare: "telling an LLM what not to do is where the actual prompt engineering
   value resides". Exclude theoretical risks, defense-in-depth nags, unchanged code, "consider library X" (slide 11).
3. **Severity-tagged structured output.** Cloudflare uses XML with critical / warning / suggestion; Claude Code uses
   Important / Nit / Pre-existing (so authors are not blamed for old bugs). Structured findings drive downstream actions
   (approve, block).
4. **Judge pass with deduplication and a bias to approve.** Coordinator dedups, re-categorises, drops speculation,
   verifies by reading code. Decision rubric: only suggestions or a few warnings -> approve (with comments); several
   warnings -> unapprove; any critical -> request changes. Claude Code uses multiple agents hunting in parallel and a
   separate vote that must confirm a finding.
5. **Risk tiers set by the change, not the author.** Cloudflare: trivial (<=10 lines, <=20 files: 2 agents, cheaper
   coordinator), lite (<=100 lines: 4 agents), full (>100 lines or >50 files or any security-sensitive path: 7+).
   Measured cost per review: trivial $0.20, lite $0.67, full $1.68 avg (P99 $5.05); ~130k reviews. Claude Code:
   Quick/Standard/Deep modes; some paths (CI workflows, owner-marked sensitive) always need a human; agent approvals
   never count as the required human approval; an approval holds for one commit only.
6. **Reviews must converge.** Anthropic saw a PR loop >50 times overnight between an agent author and an agent reviewer;
   ~59% of what was flagged on re-review was old code. Fix: cap cycles (ask the author to rethink after three),
   re-review only the new diff, name the whole class of bug, never re-report known issues, track cycles-to-pass
   alongside recall.
7. **Incidents are the eval set.** Collect incident-causing PRs, their reverts/fix-forwards, have engineers confirm the
   bug location, run the reviewer against the set daily, and rescore on any prompt/tool/model change. Measure noise via
   human reaction (fixed / rejected / intentional / didn't matter) and run on known-clean PRs for false positives
   (Anthropic; slide 13; Greptile).
8. **Verification before review.** Boris Cherny estimates giving the agent a verification step (run tests, build,
   screenshot vs design) improves output 2-3x. Review happens pre-PR via a fresh-context subagent, `/code-review`,
   `/security-review`; recurring findings get fixed at the source (skill, lint rule, CLAUDE.md).
9. **REVIEW.md for reviewer rules.** Brief; define what "failure" means, limit nitpicking, list ignored paths, require
   file + line references, require a top-level summary with finding count or an explicit "no issues". Keep CLAUDE.md
   short and referencing other docs.
10. **Save tokens with shared context.** Cloudflare writes per-file patches to disk and one shared-context file instead
    of pasting the diff into each of seven prompts (would cost 7x); filter lockfiles, minified/generated files (but keep
    DB migrations); use a cheap model to triage file reads and pass a narrower set to the frontier model (Greptile).
11. **Production hygiene for CI reviewers.** Pass long prompts via stdin (ARG_MAX), JSONL logs, a "Model is thinking...
    (Ns)" heartbeat every 30 s (stopped users cancelling jobs), strip prompt-boundary XML tags from MR text (injection),
    circuit breaker + failback chain per model family, a "break glass" comment that forces approval, per-task and
    overall timeouts (5 min / 25 min).
12. **Review the agent docs too.** Cloudflare's AGENTS.md reviewer grades change materiality (package manager / test
    framework / CI changes = high) and flags AGENTS.md over 200 lines, generic filler and tool names without runnable
    commands.

## Readings and videos

**Layered Code Review and Risk-Based Human Oversight (Addy Osmani on X, reposting the Claude Code team's article).**
Fetched via r.jina.ai. Between June and September PR merges more than doubled while reverts fell >40%; the monorepo went
from ~2,500 to >30,000 changes per day. Goal: most PRs merge with at most one human in the loop, with revert/incident
rates as guardrails. Seven layers (pre-PR verification, AI review, blocking security review, blocking checks,
risk-scaled human approval, merge queue/flags/staged rollout, fast rollback). Substantive review comments rose from 16%
to 54% of PRs. Humans keep "should we build this", dangerous code (billing, updater, CI), architecture, verifying
evidence, and accountability. Learning the codebase is done through on-demand explainers rather than reading diffs. Ends
with a concrete adoption checklist. Highly reusable. The figures (Fig A-F) are images on X and were not downloaded;
slides 8-9 reproduce two of them.

**Coordinating Specialist Review Agents at Scale (Cloudflare blog, "Orchestrating AI Code Review at scale").** Most
detailed system description of the week: OpenCode as a server-first agent, a plugin architecture
(bootstrap/configure/postConfigure), a coordinator that spawns up to seven reviewers via a `spawn_reviewers` tool, risk
tiers and costs, circuit breakers and failback chains, a remote config Worker to reroute providers within seconds,
incremental re-review that tracks resolved threads, and an honest limitations list (architecture awareness, cross-system
impact, concurrency bugs, cost scaling with diff size). Worth keeping nearly in full.

**Beyond the Diff: Context, Testing, and Model Selection (Greptile, "How to build a code review agent", Oct 2026).** A
naive "webhook + sandbox + agent" can be built in a day but is expensive ($3-5, up to $10-20 per run, run 2-3 times per
PR), noisy, non-deterministic and hard to evaluate. Five improvements: prompt tuning plus a historic-bug dataset to
hill-climb; model inversion; codebase context (MCP gateway to docs/tickets, an indexer or agent-maintained wiki, plus
reverts/incidents in the wiki); autonomous testing (dev server + browser, map code areas to user flows); cheaper models
for sub-tasks such as file-read triage.

**Silas Alberti guest talk.** Could not access; no public recording found (see Sessions).

## Relevance to the DTU MLOps agentic modules

- **A6 Agent review bot (primary).** Borrow the slide 10 fan-out + judge diagram, the slide 11 flag/do-not-flag prompt,
  Cloudflare's severity rubric and approval table, risk tiers, REVIEW.md contents, and the "model inversion" rule
  (review with a different family than the coder). A small student version: GitHub Action, 2-3 specialist prompts
  (security, ML-correctness/reproducibility, code quality) plus a judge, structured findings, one-commit-scoped
  approvals.
- **A5 Simple evaluations.** Incident/revert PRs as an eval set (Anthropic), historic PRs with seeded bugs, noise
  measurement via human reaction, running on known-clean PRs, rescoring on every prompt/model change.
- **A2 Agent safety.** Prompt-boundary tag stripping, agent approvals do not satisfy human approval, sensitive paths (CI
  workflows) always need a human, break-glass override, fresh-context reviewer.
- **A4 Skills.** Engineering standards stored in a skill knowledge base (slide 7), REVIEW.md/CLAUDE.md conventions,
  fixing recurring findings at the source, AGENTS.md reviewer (200-line limit, runnable commands).
- **A1 Set up a coding agent.** Pre-PR verification (run tests/build, show proof), formatter/linter hooks,
  `/code-review` and `/security-review` locally.
- **A3 Parallel agents.** Concurrency design in Cloudflare's `spawn_reviewers`: per-task timeouts, shared context file
  on disk, cost 7x pitfall.
- **A7 MCP servers.** Greptile's MCP gateway to docs/Jira; Cloudflare's MCP comment server that auto-resolves fixed
  threads.
- **A9 Always-on agents.** Nightly runs of review agents over the current codebase; agent that fixes review findings
  overnight; convergence limits so author-agent and reviewer-agent do not loop.
- **A11 Reflecting on agent use.** Human roles that remain (what to build, dangerous code, accountability), "you land
  it, you own it", team-context loss when machines do the reading.
- **A8 Agent-assisted deployment (weak).** Merge queue, feature flags, staged rollout, one-step revert from the
  Anthropic checklist.
- ML-specific angle (not covered by the sources): risk tiers could treat data, config and training-code changes as high
  risk and need reproducibility checks.

## Sources

- Slides: /tmp/tmsd/raw/week06/10-27-slides.pdf (16 pages; figures extracted from pages 6, 8, 9, 10, 11)
- Syllabus: /home/nsde/workspace/dtu_mlops/research/cs146s_fall26/syllabus.json
- <https://x.com/addyosmani/status/2114604912520921136> (via <https://r.jina.ai/> copy at
  /tmp/tmsd/raw/week06/readings/addy.txt)
- <https://blog.cloudflare.com/ai-code-review> (/tmp/tmsd/raw/week06/readings/cf.txt)
- <https://greptile.com/blog/how-to-build-a-code-review-agent> (/tmp/tmsd/raw/week06/readings/gr.txt)
- <https://cognition.ai/blog/devin-review> (search result only, not read)
