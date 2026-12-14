# Week 1: The Internals of Coding Agents

Week 1 of CS146S (Fall 2026, instructor Mihail Eric) has two lectures, a build session and an anatomy session, plus
three readings. On 9/22 the course is introduced and a working coding agent is built in about 200 lines of Python. The
loop is: send the conversation to an LLM, parse tool requests, execute them locally, append the results, repeat. On 9/24
the lecture shows what a production harness (Claude Code with Opus 5.5) wraps around that loop. The method is to
intercept the real API requests with a Wireshark-like proxy and read the system prompt, the tool list, CLAUDE.md
injection, plan-mode prompt, skill injection, subagent call and compaction prompt. The readings add Anthropic's "seeing
like an agent" tool-design lessons and an academic source-level analysis of Claude Code. The recurring thesis is that
the harness trend is toward fewer, more powerful tools, shorter prompts, and context as the scarce resource. Assignment
1 has students capture and unpack their own Claude Code traces.

## Sessions

### Tue 9/22: Course intro + build Claude Code in 200 lines

**Intro (slides 1-9).** The framing is "principles not tools" (slide 6) and the takeaway slide (slide 7): focus on
skills AI has not replaced (product understanding, architecture taste, communication), "LLMs are only as good as you
are" (good context gives good code; if you cannot understand your codebase neither can an LLM), prevent AI slop,
experiment aggressively. Logistics (slides 8-10): 6 weekly assignments, 3-4 OSS contributions with 15 partner projects,
a final project, grading 50/15/30/5 (project/assignments/OSS/participation).

**Build (slides 11-13 and `artifacts/9-22-completed_code.py.txt`).** The architecture is a user talking to a harness,
which talks to an LLM and a set of tools (slide 11). Slide 12 gives the recipe: read input in a terminal and keep
appending to a conversation; tell the LLM which tools exist; it asks for a tool at the right time; you execute it
offline and return the response. The completed code shows how little is needed:

- Three tools: `read_file`, `list_files`, `edit_file`. `edit_file` does an exact-string replace of the first occurrence
  of `old_str`. An empty `old_str` creates or overwrites the file, and a missing `old_str` returns the string "old_str
  not found".
- The tool registry is a dict from name to Python function. The tool description given to the model is generated from
  `inspect.signature` and the docstring (`get_tool_str_representation`).
- The system prompt contains the tool list and a text protocol: reply with exactly one line `tool: NAME({json})`.
  `extract_tool_invocations` parses that line with a regex-free split and `json.JSONDecoder().raw_decode`.
- There is no native function-calling API. Tool results come back as a user message `tool_result({...})`.
- Two nested loops: the outer reads user input, the inner calls the LLM and executes tools until a response contains no
  tool line.

The accompanying public screencast (about 44 minutes) re-implements the same file live (see Readings and videos).

### Thu 9/24: Anatomy of a modern coding agent (system prompts deep dive)

The slides list the harness components (slide 6) and the lecture walks through each using a captured trace of a small
to-do CLI project. Transcript references are to `9-24-transcript.txt` (timestamps in the file).

- **Harness diagram (slide 7).** Context inputs (system prompt, AGENTS.md, tool list, skills) feed the agent loop
  (context window, model, tool execution). Harness mechanisms attach to the loop: compaction acts on the context window,
  plan mode on the model (read-only tools), subagents on tool execution.
- **Tool list (slide 8, transcript ~16:00-33:00).** About 40 built-in tools; the full name, description and JSON schema
  of every tool is injected into every request. MCP tools appear with an `mcp__<server>` prefix and are in that same
  block. File access, Bash, Monitor, WebSearch/WebFetch, LSP, agent tools, plan/worktree tools, cron/scheduling tools,
  MCP resource tools, AskUserQuestion, Skill and others are listed in `artifacts/tool_list.md`. The post-training point:
  the model has been optimised for these tools.
- **System prompt (slide 9, ~34:30-43:00).** A static blueprint set by the harness covering behaviour, guardrails and
  environment. In the trace it is about 50-80 lines for Opus 5.5, down from 200-250 lines a month or two earlier,
  because git and task-handling instructions were absorbed into the weights; an 8% cut was mentioned. It also contains
  the memory instructions (flat files at a project path) and environment info.
- **CLAUDE.md / AGENTS.md (slide 10, ~44:00-48:00).** The user-controlled counterpart to the system prompt. In the trace
  it is injected into the first user message inside a block saying the instructions override defaults and must be
  followed exactly, along with system reminders the user never typed. Advice: include run and test commands, a project
  map, not much more; too much "overconstrains" the agent. CLAUDE.md can be a symlink to AGENTS.md.
- **Plan mode (slide 11, ~48:00-51:00).** A tool switches the harness into plan mode and injects a prompt
  (`artifacts/plan_mode.md`): five phases (understand with up to 3 Explore subagents in parallel, design with up to 3
  Plan subagents, review with AskUserQuestion, write the plan file, call ExitPlanMode). Only the plan file may be
  edited.
- **Skills (slide 12, ~51:00-53:30).** A written procedure: a prompt plus tool calls or scripts, invoked proactively or
  by the user. A SKILL.md is injected when invoked; only short metadata is in context before that (progressive
  disclosure).
- **Subagents (slide 13, ~53:30).** Fresh context, custom system prompt, explicit tool call, only the final result
  returns to the parent; parallelism costs tokens. `artifacts/subagent_prompt.md` shows a delegated read-only
  performance analysis with explicit constraints (do not modify repo, use a scratch dir, required report format).
- **Hooks and compaction (slides 14-15, ~55:00).** Hooks are code or prompts inserted at lifecycle points (details
  deferred). Compaction replaces history with a model-written summary, automatically near the limit or manually; it can
  be lossy. The compaction prompt (`artifacts/compaction_prompt.md`) forbids tools and demands an `<analysis>` block
  then a `<summary>` with 9 fixed sections.
- **Principles (slide 16).** Simplicity (few powerful tools: sql, bash), mind the context window and avoid the "dumb
  zone", and make prompts easy to adapt.

![Harness anatomy (slide 7, 9-24)](figures/9-24-slide07.png) _The single best map of what surrounds the agent loop: four
context inputs on the left, four harness mechanisms on the right._

![Agent loop recap (slide 11, 9-22)](figures/9-22-slide11.png) _The base architecture the 200-line build implements:
user, harness, tools, LLM._

![Build steps (slide 12, 9-22)](figures/9-22-slide12.png) _The minimal recipe: append to a conversation, advertise
tools, execute tool requests offline._

![Takeaways (slide 7, 9-22)](figures/9-22-slide07.png) _The course thesis: human-agent engineering, context quality,
anti-slop._

![Principles of effective harnesses (slide 16, 9-24)](figures/9-24-slide16.png) _Three design rules to reuse when
teaching harness choices._

## Golden nuggets

1. **The agent loop is tiny.** About 200 lines: a conversation list, a tool registry, a parser for tool requests, two
   nested loops. Everything else is "filler" in the instructor's words. Good for a from-scratch A1 warm-up
   (`artifacts/9-22-completed_code.py.txt`).
2. **A tool is a function whose docstring and signature become prompt text.** Clear docstrings and typed arguments
   matter, including for MCP servers (transcript ~16:38). The code derives descriptions with `inspect.signature` and
   `__doc__`.
3. **Tool lists cost context on every request.** About 40 built-ins plus every MCP tool; early GitHub MCP exposed about
   110 tools. Start with 3-5 powerful tools (Bash, SQL) and expand (transcript ~33:00). Anthropic's own bar for adding a
   tool is "high" (reading 2; about 20 tools in Claude Code).
4. **System prompt shrinks as models improve.** 200-250 lines down to about 50-80 as behaviours move into the weights;
   the user cannot edit it but pays its tokens (tens of thousands before the first user message, per the lecturer).
   Prompt length should be easy to change.
5. **Keep CLAUDE.md/AGENTS.md minimal.** Exact test command, exact server command, a short project map; avoid code
   blocks. More text can "overfit" the agent to your instructions. Symlink CLAUDE.md to AGENTS.md. Memory as flat files
   is competitive with RAG/GraphRAG.
6. **Read the real request.** Intercept Claude Code traffic with a proxy and inspect the JSON (`system`, `messages`,
   `tools`). The first user message contains injected system reminders and CLAUDE.md. This is Assignment 1 and a good
   observability exercise.
7. **Plan mode is a prompt plus a gated toolset.** Five phases, parallel Explore agents, AskUserQuestion for
   requirements, one writable plan file, ExitPlanMode for approval (`artifacts/plan_mode.md`). Reuse the phase structure
   in a team plan template.
8. **Subagent briefs should be self-contained and constrained.** Fresh context means the brief must state repo paths,
   what not to touch, where to write scratch files, and the return format (`artifacts/subagent_prompt.md`).
9. **Compaction prompt design.** Text-only instruction, analysis scratchpad then structured summary with fixed sections
   including "All user messages" and verbatim security constraints; custom focus instructions can be appended ("focus on
   performance quality") (`artifacts/compaction_prompt.md`).
10. **Revisit tool assumptions as models improve (reading 2).** TodoWrite plus reminders every 5 turns became limiting;
    replaced by a Task tool for inter-agent coordination. RAG for context was replaced by Grep so the model builds its
    own context.
11. **Progressive disclosure over new tools.** Add capability through skills and a docs-reading subagent (Claude Code
    Guide) rather than a new tool or longer system prompt (reading 2).
12. **Humans stop reading permission prompts.** Users approve 93% of prompts, so Anthropic moved to sandboxes and
    classifiers; auto-approve rates rise from about 20% (under 50 sessions) to over 40% (750 sessions) (reading 3,
    citing Anthropic studies).

## Readings and videos

**Building a Coding Agent (YouTube s7ZzkdvCMDY, 44:30, titled "How to code Claude Code in ~200 lines of code").** The
Gemini-based video tool was rate limited (free tier), so I used auto-captions only (no frames viewed). The speaker
live-codes the same agent as the 9/22 lecture: scaffold of about 60-70 lines, then the loop, then `read_file`,
`list_files`, `edit_file` with an OpenAI client, ending at roughly 207 lines. Notable details: on "old string not found"
the toy just reports it, while real IDEs add fallback behaviour (about 40:00); the final demo creates `hello.py` and
then edits it to add a multiply function (about 42:00). No diagrams were verified because frames were not extracted.

**Lessons from Building Claude Code: Seeing like an Agent (Thariq, x.com).** Fetched via r.jina.ai. The author asks how
to shape the action space and proposes imagining solving a hard math problem with paper, a calculator or a computer:
give tools shaped to the model's abilities, then read its outputs. Case studies: (1) AskUserQuestion, after two failed
attempts (extra parameter on ExitPlanMode confused the model; a custom markdown output format was unreliable) became a
blocking modal tool; (2) TodoWrite with 5-turn reminders replaced by Tasks with dependencies and shared state for
subagents; (3) RAG replaced by Grep and then skills with progressive disclosure; (4) a Claude Code Guide subagent
instead of docs in the system prompt, to avoid context rot. Keep: "the bar to add a new tool is high", "support a small
set of models", "an art, not a science".

**Dive into Claude Code (arXiv 2604.14228, v3, MBZUAI VILA Lab).** Downloaded and read the abstract, sections 2-3, 4.5,
5.1, 7.3 and 8.1 (not every section). A source-level analysis of the TypeScript code. Core is a while-loop; most code is
around it. Five values (human decision authority, safety, reliable execution, capability amplification, contextual
adaptability) lead to 13 principles (Table 1: deny-first, graduated trust, defence in depth, context as scarce resource,
append-only state, minimal scaffolding, and so on). Details worth keeping: seven independent safety layers (section
3.5); seven permission modes from plan to bypassPermissions with deny rules always beating allow rules (5.1); five-layer
graduated compaction (budget reduction, snip, microcompact, context collapse, auto-compact) with "least disruptive
first" (7.3); five loop stop conditions (4.5); subagents return only summary text (8.1); a concluding concern that the
tool offers little support for long-term developer learning. It also compares with OpenClaw and Hermes Agent. Companion
repo: github.com/VILA-Lab/Dive-into-Claude-Code.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent:** borrow the 200-line build (`artifacts/9-22-completed_code.py.txt`, slide 12) as an
  optional "what is inside" exercise, and the trace-capture exercise (proxy plus reading `system`, `tools`, `messages`)
  to show students what the agent actually sends. Slide 7 (9-24) works as the orientation diagram. Also the AGENTS.md
  advice (minimal, exact commands, symlink CLAUDE.md).
- **A2 Agent safety:** paper section 3.5/5.1 (seven layers, deny-first, permission modes, the 93% approval figure) and
  the plan-mode prompt as a read-only mode example.
- **A3 Parallel agents:** subagent slide 13, `artifacts/subagent_prompt.md` as a template for a self-contained brief,
  the "fresh context, summary returns" and token-cost trade-off, plus plan mode's "up to 3 parallel Explore agents".
- **A4 Creating good reproducible skills:** the skills slide and progressive disclosure from reading 2 (metadata first,
  body on invocation). Week 1 only previews skills; the dedicated lecture is later.
- **A5 Simple evaluations:** limited here. The paper's "agents praise their own work" point motivates separate
  evaluators. Slide 5 (9-24) is a vendor benchmark table, not useful.
- **A7 MCP servers:** tool docstrings become prompt text; the `mcp__` prefix; tool bloat (110-tool GitHub server) argues
  for small, purpose-built servers; MCP is the primitive, skills wrap it.
- **A9 Always-on agents:** the tool list shows cron and scheduling tools (`artifacts/tool_list.md`); Claude Code's
  compaction and append-only session storage (paper section 9) matter for long-running agents.
- **A11 Reflecting on your agent use:** the paper's section 13.6 on long-term developer capability, and the course
  takeaway "LLMs are only as good as you are".
- **Context management (cross-cutting, any module):** compaction prompt and the "dumb zone" concept.
- No clear link to A6, A8, A10 in this week.

## Sources

- <https://themodernsoftware.dev> (course; syllabus in
  `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/syllabus.json`)
- <https://youtube.com/watch?v=s7ZzkdvCMDY> (captions only)
- <https://x.com/trq212/status/2027463795355095314> (via r.jina.ai)
- <https://arxiv.org/pdf/2604.14228> (local: `/tmp/tmsd/raw/week01/readings/dive.pdf`)
- Local: `/tmp/tmsd/raw/week01/9-22-slides.pdf`, `9-24-slides.pdf`, `9-24-transcript.txt`, `9-22-completed_code.py.txt`,
  `prompts/*.md`
- Copied artifacts: `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/week01/artifacts/`
