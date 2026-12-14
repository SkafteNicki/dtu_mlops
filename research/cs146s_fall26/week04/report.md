# Week 4: Customizing Your Agent and Repository

Week 4 moves from using a coding agent to shaping one. The Tuesday lecture (Mihail Eric, 10/13) is a short, 14-slide
survey of the four customization levers (agent behaviour files, hooks, skills, subagents), plus MCP, and ends with a
"context story" slide showing everything that competes for the context window. The Thursday session (10/15) was a guest
talk by Boris Cherny, creator of Claude Code; no slides, transcript or recording were available, so it is covered only
from public secondary write-ups. The four readings are far richer than the slides and carry most of the week's value:
HumanLayer's guide to writing CLAUDE.md, Factory's AGENTS.md docs, Anthropic's decision table for where an instruction
should live, and an opinion piece arguing MCP and skills are complementary rather than competing.

## Sessions

### Tue 10/13: Customizing your agentic setup (slides: `10-13-slides.pdf`, 14 slides; no transcript)

- **APIs vs MCP vs Skills (slide 3).** APIs are called by a developer or SDK, who owns auth, retries, pagination and
  validation. MCP exposes tool definitions to the agent runtime in a standard way ("tool calls"), the main mechanism for
  reaching external resources. Skills are reusable task procedures that teach an agent how to do a job, often
  orchestrating several tools; a "workflow abstraction". Slide 4 lists MCP perks: seamless auth, easy versioning and
  updates, portability across clients, native sandboxing for remote MCP.
- **Why customize (slide 6).** "Maximum productivity requires taking control of your stack." Slide 7 names the four
  levers: behaviour files (CLAUDE.md/AGENTS.md), hooks, skills, subagents.
- **Designing an optimal AGENTS.md (slide 8).** "README for the agent." Suggested structure: project overview (map of
  the codebase), build/test commands (e.g. "use maven instead of gradle"), code style, testing instructions, security
  considerations, stack gotchas ("React 18 with TypeScript, Vite NOT React"). Rules: make instructions universally
  applicable, avoid code snippets (they go stale), keep it under 300 lines, and in large repos use nested files with the
  root AGENTS.md acting as a router ("for API gateway design, see docs/API-GATEWAY.md").
- **Hooks (slide 9).** Deterministic scripts on lifecycle events (PreToolUse, PostToolUse, UserPromptSubmit,
  PreCompact...). Uses: sanitize prompts, block sensitive actions, run linter/formatter on generated code, run tests
  when a task completes.
- **Skills (slide 10).** Frequently used prompts stored as files: running tests, planning, research, code review,
  verifying outputs.
- **Subagents (slide 11).** Runtime delegation with clean context separation; only the final message returns; name,
  description and tool list load at session start; invoked implicitly or explicitly. Use cases: explore the codebase,
  simplify code after a change, end-to-end testing, side tasks.
- **MCP servers (slide 12).** Use-case map: Jira/Linear (issues, kick off tasks), Notion/Confluence (issues from specs),
  Datadog/Sentry (production debugging), Redshift (data debugging), Context7 (fresh library docs, fewer hallucinations),
  Arize (take test-run output and suggest new experiments).
- **The context story (slide 13).** A stacked diagram of what fills the window: system prompt, Memory.md, env info, MCP
  tools, skills, global AGENTS.md, local AGENTS.md. The implicit message: every lever costs tokens.

![APIs vs MCP vs Skills (slide 3)](figures/10-13-slide03.png) _Concise three-way definition of the integration layers;
good opener for an agent-concepts module._

![AGENTS.md design rules (slide 8)](figures/10-13-slide08.png) _The lecture's checklist for an AGENTS.md: structure,
universality, no snippets, under 300 lines, nested router._

![Hooks (slide 9)](figures/10-13-slide09.png) _Hook event types and the typical use cases (lint, block, test)._

![Subagents (slide 11)](figures/10-13-slide11.png) _Subagents as context isolation: only the final message returns._

![MCP use cases (slide 12)](figures/10-13-slide12.png) _Concrete MCP servers by category, including experiment tracking
(Arize), which is relevant to MLOps._

![Context stack (slide 13)](figures/10-13-slide13.png) _Everything that competes for the context window; motivates
keeping each layer lean._

### Thu 10/15: Guest Boris Cherny (Claude Code, Anthropic)

No slides, transcript or public recording found. A web search only turned up secondary write-ups of his January 2026 X
thread on his personal workflow (not a transcript of this talk, and unverified), so treat these as approximate: reusable
subagents for recurring jobs (code simplifier, build checker, test runner) to protect main context; a PostToolUse hook
that formats code after edits to avoid CI failures; Stop hooks to verify long-running work; tagging Claude on coworkers'
PRs to add learnings to the shared CLAUDE.md (reportedly about 2.5k tokens); many parallel sessions; and, most often
cited, give Claude a way to verify its own work. Original thread reportedly at x.com/bcherny/status/2017742741636321619
(not fetched).

## Golden nuggets

1. **Instruction budget.** Frontier thinking models follow roughly 150-200 instructions reliably; Claude Code's own
   system prompt already holds about 50. Smaller models decay exponentially, frontier ones roughly linearly, and adding
   instructions degrades adherence to all of them uniformly, not just the later ones (HumanLayer).
2. **Claude may ignore your CLAUDE.md.** Claude Code wraps it in a system reminder saying the context "may or may not be
   relevant" and should not be addressed unless highly relevant. Content that is not universally applicable raises the
   odds that the whole file is ignored (HumanLayer, found via a logging proxy on `ANTHROPIC_BASE_URL`).
3. **Length targets.** Slides: under 300 lines. HumanLayer: under 300, their root file is under 60. Anthropic: under 200
   lines, with an owner, reviewed like code. Factory caps: 80,000 characters at initial load, 40,000 per dynamic
   discovery.
4. **Never send an LLM to do a linter's job.** Put style rules in a formatter/linter and run it from a Stop or
   PostToolUse hook that feeds errors back to the agent; prefer auto-fixing linters (HumanLayer).
5. **"Always do X" belongs in a hook; "never do X" belongs in a hook or permission, not prose.** Prompted rules fail
   under long sessions, ambiguity or prompt injection. A PreToolUse hook that exits with code 2 denies a call; managed
   settings are the only org-wide, non-overridable guardrail (Anthropic).
6. **Placement table (Anthropic).** CLAUDE.md = facts held always; path-scoped rules (`paths:` frontmatter) =
   constraints for part of the tree; skills = procedures (a 30-line procedure in CLAUDE.md is a smell); subagents = side
   tasks returning only a summary; hooks = deterministic automation, zero context cost; output styles replace the
   default system prompt (they drop coding instructions unless `keep-coding-instructions: true`).
7. **Compaction behaviour differs per mechanism.** Root CLAUDE.md is re-read after compaction; subdirectory CLAUDE.md
   and path-scoped rules are lost until the directory is touched again; invoked skills are re-injected up to a shared
   budget (oldest dropped first); hooks bypass compaction entirely.
8. **Progressive disclosure.** Keep a short root file that lists task-specific docs (`agent_docs/running_tests.md`,
   `database_schema.md`...) with one-line descriptions; prefer `file:line` pointers over copied snippets (HumanLayer;
   echoed by slide 8's "root as router").
9. **Do not auto-generate CLAUDE.md with `/init`.** It touches every phase of every workflow, so a bad line multiplies
   into bad research, plans and code; hand-craft each line (HumanLayer).
10. **Skill as cheat sheet for an MCP server.** After hitting gotchas (date format YYYY-MM-DD, truncated search
    results), ask the agent to write them into a skill so every later session starts informed. MCP is the connector, the
    skill is the manual (David Mohl).
11. **Verification section in AGENTS.md.** Factory's template ends with "Before completing, run 1. test 2. typecheck 3.
    lint; if a command fails, fix and rerun", and contrasts concrete rules ("Run `pnpm test -- path/to/file.test.ts` for
    focused changes") with unverifiable ones ("Be careful"). Do not duplicate rules across CLAUDE.md and AGENTS.md just
    because both names are read.
12. **Subagent vs skill.** Use a subagent when intermediate output would clutter the main thread (deep search, log
    analysis, dependency audit); use a skill when you want to watch and steer each step in the main thread (Anthropic).
    Subagents can nest up to five levels.

## Readings and videos

- **I Still Prefer MCP Over Skills (david.coffee).** Argues skills are good for pure knowledge (commit-message style,
  teaching existing tools, jargon, secrets patterns like "use fnox here") but poor as capability carriers when they
  require installing a CLI: CLIs are not runnable in ChatGPT or web Claude, create secret-management and deployment
  mess, and loading a whole SKILL.md bloats context. Remote MCP gives zero-install, instant updates, OAuth, portability,
  natural sandboxing and tool search. Conclusion: MCP is the connector, skills are the manual, and the best combination
  is a skill documenting an MCP's quirks. Author promotes his own MCP hosting products; discount accordingly.
- **AGENTS.md (Factory Docs).** Practical how-to: one root file, commands first, conventions and safety rules, commit
  it. Includes a "what to include" table, root and nested templates, discovery rules (walks from cwd up to git root;
  `.factory/`, `.agents/`, `~/.agents/` locations; reading or editing files in a directory triggers nested loading,
  shell commands do not), precedence (user request > nested > root > personal), compatible filenames, and what to avoid
  (secrets, stale directory inventories, temporary task notes).
- **Steering Claude Code (Anthropic).** The decision framework for seven instruction mechanisms with a table of load
  time, compaction behaviour, context cost and use case, plus "if you find yourself doing X, move it" heuristics. Most
  reusable single page of the week.
- **Writing a Good CLAUDE.md (HumanLayer).** WHAT/WHY/HOW framing, the instruction-budget argument, the "may not be
  relevant" wrapper, progressive disclosure, the linter point, and the anti-`/init` stance.
- **Boris Cherny talk:** not accessible (see above). No YouTube readings this week, so the video skill was not used.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent:** teach AGENTS.md/CLAUDE.md as the first customization. Borrow slide 8 checklist,
  Factory's root template and Verification section, HumanLayer's WHAT/WHY/HOW and "under 300 lines" rule. An
  MLOps-flavoured exercise: write an AGENTS.md with `uv run`, `invoke` tasks and pre-commit commands (as this repo
  already does).
- **A2 Agent safety:** the "never do X is not a prompt" nugget (Anthropic article); PreToolUse hook with exit code 2;
  managed settings; slide 9 uses (block sensitive actions, sanitize prompts). Also Factory's Safety section.
- **A3 Parallel agents:** subagent context isolation (slide 11, Anthropic subagent section), the
  planner/implementer/reviewer pattern from the syllabus, plus the Cherny parallel-sessions tip (secondary source).
- **A4 Creating good reproducible skills:** skills vs CLAUDE.md vs rules placement table; Mohl's "skill as MCP cheat
  sheet"; Factory's guidance to move runbooks into skills; invoked-skill re-injection budget.
- **A5 Simple evaluations:** hooks that run tests/lint on Stop as a deterministic check; "verification" sections; the
  Cherny "give the agent a way to verify" tip.
- **A6 Agent review bot:** reviewer subagent; slide 11 "simplify code after a change"; Cherny's tagging Claude in PRs to
  harvest CLAUDE.md learnings.
- **A7 MCP servers:** slides 3, 4 and 12 (APIs vs MCP vs skills, perks, use cases including Arize experiment tracking,
  Context7) plus the Mohl article for the MCP-vs-skill debate and when to pair them.
- **A8 Agent-assisted deployment:** nested AGENTS.md for deploy paths needing approval and generated-file rules
  (Factory); deploy runbooks as skills (Anthropic).
- **A9 Always-on agents:** hooks as the unattended guardrail layer, Stop hooks for verification, and the compaction
  table for long-lived sessions.
- **A10 Autoresearch-style optimisation:** slide 12 Arize example (test-run output suggests new experimental runs);
  agent loops built from skills plus hooks (Anthropic).
- **A11 Reflecting on your agent use:** the context stack (slide 13) and instruction-budget numbers as a lens to audit
  one's own CLAUDE.md; "keep an owner and review it like code".

## Sources

- Local: `/tmp/tmsd/raw/week04/10-13-slides.pdf`; extracted readings in `/tmp/tmsd/raw/week04/readings/`
- <https://david.coffee/i-still-prefer-mcp-over-skills>
- <https://docs.factory.com/harness/agents-md>
- <https://claude.com/resources/articles/steering-claude-code-skills-hooks-rules-subagents-and-more>
- <https://hlyr.dev/blog/writing-a-good-claude-md>
- Secondary Cherny write-ups via web search (unverified):
  <https://www.infoq.com/news/2026/01/claude-code-creator-workflow>,
  <https://dev.to/sivarampg/how-the-creator-of-claude-code-uses-claude-code-a-complete-breakdown-4f07>
