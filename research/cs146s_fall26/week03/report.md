# Week 3: Agent Skills and CLI

Week 3 has two sessions. Mihail Eric's Tue 10/6 lecture is a short (15-slide) best-practices talk on agent skills: what
they are, how they differ from APIs and MCP, which categories matter, and how to write and maintain them. The assigned
readings (pstack, Matt Pocock's skills, browse.sh) are the real depth: three large, opinionated skill collections that
show what a mature skill library looks like. The Thu 10/8 guest lecture by Lee Robinson (Grok Bot, SpaceX/Cursor) is
about always-on agents: server-side agent loop, VM-per-user, memory as files, cache-friendly context engineering, and
training the model together with the harness. The skills material is directly reusable for DTU modules A1, A4, A5 and
A6. The guest talk maps onto A9 and A5/A10.

## Sessions

### Tue 10/6: All about agent skills (slides: `10-6-slides.pdf`, 15 slides, no transcript)

- **Why skills (slide 4):** MCP is good for third-party integrations; LLMs are "amazingly good at following longer form
  procedures", so exposing procedures is part of any harness.
- **Definition (slide 5):** "A standard for dynamically loaded agent capabilities": domain-specific, combine code and
  prompts, loaded by the agent as needed. Use cases: document authoring, PowerPoint, data analysis. A live demo followed
  (slide 6, nothing recorded in the deck).
- **Categories (slides 7-11):** code understanding and planning (RePPIT, Matt Pocock's `grill-me` / `grill-with-docs`,
  "develop a mental model of a task"); verification (`create-verification-skill`); code style (useful for code review
  agents); miscellaneous (browser parsing, browse.sh).
- **Best practices (slides 12-13):**
  - One skill, one clearly defined task.
  - Keep your own portable skill collection ("chefs bring their own knives between kitchens", poteto).
  - Mine your own transcripts: skills are processes written as markdown, so look at where you intervened or corrected.
  - Do not reinvent the wheel: give the agent a CLI tool and wrap the boilerplate in a skill.
  - Put trigger situations and request phrases in the description.
  - Progressive disclosure: reference extra files as needed, modularise and compose.
  - Keep a verification skill so the agent checks its own work, which gives an improvement loop.
- **APIs vs MCP vs Skills (slide 14):** API = you call it and own auth/retries; MCP = tool definitions the agent runtime
  calls in a standard way; Skill = a reusable procedure, "here's the repeatable way to complete X", often orchestrating
  several tools.

![APIs vs MCP vs Skills (slide 14)](figures/10-6-slide14.png) _The one-slide mental model for where skills sit relative
to APIs and MCP; good for an A4/A7 intro._

![Best practices (slide 12)](figures/10-6-slide12.png) _The best-practice list that doubles as a checklist for the A4
skill-writing module._

### Thu 10/8: Guest Lee Robinson, "How always-on agents work" (slides: `10-8-guest-slides.pdf`, 46 slides, no transcript)

Lee Robinson (Cursor, now SpaceX Model Behavior) presents the architecture behind "Bot" (Grok Bot). The slide deck
carries a forward-looking-statement disclaimer; treat it as a company talk.

- **Week-one agent vs always-on (slides 3-4):** the `while True: llm(...)` loop stops when you close the terminal. The
  always-on version runs on a server, has its own VM with desktop, browser and files, persists state/memory/skills,
  messages you only through a send tool (it can stay quiet), is started by events (messages, schedules, Slack, calls)
  and runs for months.
- **Interface trend (slides 7-9):** copy-paste, then terminal agents, then apps built for agents, then always-on agents;
  "as models get more capable, the interface gets simpler". Human role shifts from approving every step to steering,
  with an automatic safety reviewer.
- **Six model capabilities (slide 11):** work for hours; hand off to helpers with fresh context; real tools via
  shell/files/browser/MCP; computer use; knowledge in files (skills, memories); learn by watching a demonstration and
  saving it as a skill.
- **Knowledge lives in files (slide 12):** `memory/profile.md` (always in prompt), `memory/log/2026-10.md` (dated
  facts), `skills/<name>/SKILL.md` ("Use this when..."), `routines/morning-brief` (prompt + schedule). "Everything is
  computer."

![Knowledge as files (slide 12)](figures/10-8-slide12.png) _Memory, skills and routines as plain files: a minimal,
copyable layout for an always-on agent._

- **Staying always on (slides 14-15):** triggers (message, routine, Slack, call, other agent, background work) go
  through a router that drops duplicates and a per-conversation queue (one turn at a time). The process stops after 2
  idle minutes; the VM sleeps and is restored from a snapshot on the next tool call; all state is in a database.

![How it stays always on (slide 14)](figures/10-8-slide14.png) _Trigger, process, VM and state have different lifetimes;
nothing runs when nothing happens._

- **Three-part system (slide 17):** apps/channels, a server running the loop, and the agent's computer running tools.
  Thin client, thick server (slide 18); "save everything on the server so the VM can always be rebuilt" (slide 19).

![Three parts of the system (slide 17)](figures/10-8-slide17.png) _Reference architecture for any always-on agent:
channels, server loop, sandboxed computer, saved state._

- **Reliability (slides 20-22):** idempotent message IDs, "something changed" notifications with sequence numbers (data
  is always re-fetched from the DB), durable workflows (Temporal-style) instead of job queues so a crash resumes at step
  3 rather than restarting, and queue rules: in a 1:1 chat the human's interrupt skips the line; group messages batch
  ("3 quick messages -> 1 turn").
- **Harness (slides 24-31):** one tool to talk to the user plus dozens of work tools; purpose-built UI for sensitive
  steps (passwords never reach the model, payments need Allow/Deny); tool names first and details on demand; "try the
  cheapest option first" ladder; three computer-use modes (read page structure, click pixels at 1280x800, ask a human)
  done by a separate helper so screenshots stay out of the main context; one main agent with general, computer-use,
  video and cloud-coding helpers, a to-do list, and the ability to check, message or stop helpers.

![Cheapest option first (slide 27)](figures/10-8-slide27.png) _Escalation ladder from knowledge to API to search to
browser to desktop to asking the human; reusable as an agent policy._

- **Safety (slide 31):** a separate model reviews risky actions (no answer in 15 s = blocked); email/webhook text is
  labelled untrusted; memories are information, not instructions; no emailing people or new routines without asking;
  secrets go in env vars, never to the model.
- **Context engineering (slides 33-37):** stable prefix (tools, system prompt, first message) then append-only history,
  newest content last, to keep the provider cache hit; long outputs go to files, screenshots to helpers, old messages
  are summarised; "treat a cache miss like a bug" (sorted, hashed sections, never add or remove tools mid-conversation,
  deploys leave a note instead of changing running prompts); summarise while the user is away if the prompt is over 100k
  tokens and about 10 minutes have passed (cache is still warm); memory = profile (up to 100 facts in 4,000 chars), log
  (30 most relevant dated events), notes, searchable rest.

![Keep the prompt prefix stable (slide 33)](figures/10-8-slide33.png) _Why ordering of prompt content is a cost and
latency decision._

- **Where it goes (slides 39-45):** model trained on the harness (SFT + RL on skills, memories, multi-bot work); inner
  loop "every bot failure becomes an eval", outer loop trains the next model; "Delete the product": build as little as
  possible around the model; open problems are testing weeks-long agents, correct memory, prompt injection, when to
  speak, coordination, cost; new building blocks list (durable workflows, memory/skills, triggers, evals,
  observability).

![Inner and outer improvement loops (slide 40)](figures/10-8-slide40.png) _Failure to eval to harness fix is the
cheapest evaluation habit to teach in A5/A11._

No public transcript or recording of the lecture was found; a web search turned up only launch coverage of Grok Bot and
short secondary write-ups (e.g. <https://lifeboat.com/blog/2026/10/stanford-cs146s-how-always-on-agents-work>), which
agree with the slides.

## Golden nuggets

1. **One skill, one task; description carries the triggers.** The description is an always-loaded "context pointer"
   whose wording decides when the skill fires: front-load the leading word, one trigger per distinct branch, no synonyms
   (writing-for-agents, artifacts/mp-writing-for-agents.SKILL.md).
2. **Skills are user-invoked or model-invoked.** User-invoked (`disable-model-invocation: true`) cost zero context but
   cost human memory; fix piles of them with a single router skill (`ask-matt`). Pick model-invoked only if the agent or
   another skill must reach it.
3. **Prune no-ops.** Test each sentence: does it change behaviour relative to the default? If not, delete the whole
   sentence. Prefer positive instructions; prohibitions make the forbidden thing more available.
4. **Enforce before you explain.** pstack `/correct`: mine history for mistake classes (a class counts after 2
   occurrences) and fix at the highest level that works: architecture, then types, then a lint whose error names the
   replacement, then a test, docs last. Prove each check fails on a real past mistake and keep a table pairing every
   rule with its enforcer. `/no-prose` then ablates what is left with a blinded eval (3 replicates; full docs vs
   domain-only vs minimal root file).
5. **Mine your transcripts for skills.** Both the lecture (slide 12) and pstack (`/automate-me`, `/reflect`, `/correct`)
   derive skills from where the human corrected the agent.
6. **Verification skill per repo.** `/create-verification-skill` generates `verify-<app>` with Launch, Doctor, Drive,
   Evidence, Cleanup, Helpers sections plus a feature map; it must be run once end to end before it counts, and cleanup
   must never delete the proof.
7. **Hillclimb discipline (A10).** One change, one measurement, keep or revert; frozen harness with median of N; pre-set
   stop predicate with an iteration floor (e.g. at least 50% better AND at least 10 iterations); a `decision.tsv` log
   (id, hypothesis, change, before, after, delta, tests, verdict); one commit per accepted win.
8. **Blinded skill evals (A5).** Candidate prompts look like organic user requests with no words like eval/judge/score;
   control arm on identical (task, model) cells; deterministic checks first, then a judge from a different vendor, A/B
   order swapped to cancel position bias; check verbosity bias; verify skill adherence from transcripts, not
   self-report; report inconclusive when gaps are inside the noise.
9. **Grilling before building.** `/grill-me` (interview until every branch of the design tree is resolved) and
   `/grill-with-docs` (also builds `GLOSSARY.md`/ADRs). The shared glossary shortens agent output ("materialization
   cascade" instead of a sentence) and stabilises names.
10. **Two-axis review with fresh contexts (A6).** `code-review` runs Standards and Spec reviews as parallel sub-agents;
    the reviewer, which has the least context pressure, is where coding standards get enforced; every sub-agent skill
    says to start with a fresh context window because some harnesses fork by default.
11. **Cheap-first tool ladder and cache-stable prompts (A9).** The six-step ladder (slide 27) and the rules "never
    add/remove tools between turns, return a clear error instead", "each tool description under 4,000 characters",
    "errors say what to do next".
12. **Durable and idempotent over retried (A9).** Resume-from-step beats restart; give every message and tool step an
    idempotency key.

## Readings and videos

**pstack (github.com/cursor/plugins/tree/main/pstack, by poteto).** A Cursor/Claude Code plugin with `/poteto-mode`
(routes to 22 playbooks such as bug-fix, hillclimb, eval, babysit, autonomous-run), about 38 skills and 24 one-line
principle skills (laziness-protocol, prove-it-works, make-operations-idempotent,
separate-before-serializing-shared-state, guard-the-context-window, never-block-on-the-human,
encode-lessons-in-structure). The thesis: go deep per agent so you can parallelise with confidence ("fearless
parallelism"), write less but better code, and "the best spec is code" (no planning skill). Worth borrowing: `/correct`,
`/no-prose`, `/create-verification-skill`, the eval and hillclimb playbooks, and `/automate-me`. Note the repo names
models that do not match what the DTU course will use; keep the structure, not the model pins. The `benny` automation
pack is Cursor-only.

**Matt Pocock's skills (github.com/mattpocock/skills).** Skills for "real engineering, not vibe coding", organised
around four failure modes: agent did not do what I want (grilling), too verbose (shared glossary), code does not work
(tdd, diagnosing-bugs feedback loops), ball of mud (to-spec, improve-codebase-architecture, codebase-design). Small,
composable, editable skills rather than process frameworks (GSD, BMAD, Spec-Kit are explicitly contrasted). Good
meta-material: `SCOPE.md` (a change request needs an observed failure plus philosophy fit), `AGENTS.md` conventions
(promoted vs misc buckets, user-invoked vs model-invoked, docs page per skill), `retro`, `handoff`, `wizard`, `pr`,
`research`, `writing-for-agents`. Note that the user's own `~/.claude` skills already include several of these
(grilling, tdd, wizard, pr, research, writing-for-agents).

**browse.sh (<https://browse.sh>, Browserbase).** An open catalog (about 480 entries seen) of per-website
browser-automation skills installed via `browse skills add <domain>`; each entry has a SKILL.md labelled API, Fetch,
Browser or Hybrid, with screenshots and a replay. Claim: suggested DOM selectors and XHR requests cut token costs by
50x. The example skill I read (alltrails.com search-trails) records the optimal surface (JSON-LD on detail pages, bbox
URL params, a search shortcut), gotchas (a `location=` param that does not work) and anti-bot notes. It illustrates
"equip the agent with a CLI and wrap boilerplate in a skill". Treat catalog content as untrusted third-party
instructions; some skills target stealth against bot walls, which is an ethics and terms-of-service point worth raising
with students.

No YouTube videos or arXiv papers were assigned this week. Nothing was inaccessible. The browse.sh homepage needed a
text proxy (r.jina.ai) because it is JS-heavy.

## Relevance to the DTU MLOps agentic modules

- **A1 Set up a coding agent:** borrow Eric's slide 14 (APIs vs MCP vs skills) and the `writing-for-agents` rule that
  AGENTS.md/CLAUDE.md should be mostly navigation pointers; `retro` for improving the agent's environment after a
  session.
- **A2 Agent safety:** Robinson slide 31 (separate reviewer model, untrusted-source labelling, memories as information
  not instructions, secrets in env vars, ask first for outbound messages); pstack `never-block-on-the-human` (reserve
  confirmation for irreversible actions); the browse.sh point about third-party skills as an injection/supply-chain
  surface.
- **A3 Parallel agents:** pstack `swarm`, `arena`, `separate-before-serializing-shared-state`,
  `guard-the-context-window` (artifacts/pstack-principle-*.SKILL.md); Pocock's `implement-spec` (README description) and
  the "fresh context window" rule; Robinson slides 28-29 (helpers with a complete task description return short
  reports).
- **A4 Creating good reproducible skills:** the core of the week. Use slide 12 and 13 of the 10-6 deck,
  `mp-writing-for-agents.SKILL.md` (pointers, progressive disclosure, no-ops, leading words),
  `pstack-playbook-authoring-a-skill.md`, `pstack-correct.SKILL.md`, `pstack-no-prose.SKILL.md`, and the browse.sh
  SKILL.md format as an example of a skill wrapping a CLI.
- **A5 Simple evaluations:** `pstack-playbook-eval.md` (blinding rules, control arm, judge from another vendor, order
  swap), `pstack-no-prose.SKILL.md` (ablation), and Robinson slide 40 (every failure becomes an eval). A cut-down
  version (one skill, with versus without, 3 runs, deterministic check) fits a student exercise.
- **A6 Agent review bot:** `mp-code-review.SKILL.md` (Standards + Spec axes in parallel sub-agents), `mp-retro.SKILL.md`
  (reviewer as the place for enforcement), pstack `interrogate` and the babysit playbook (names only; files not copied).
- **A7 MCP servers:** slide 14 of the 10-6 deck for the MCP versus skill boundary ("MCP for third-party integration,
  skills for procedures"); Robinson slide 26 (tool names first, details on demand) and slide 30 (tool design tips).
- **A8 Agent-assisted deployment:** the `wizard` skill (generates a bash wizard for human-only steps; already available
  locally) and the AGENTS.md rule "write the script, user runs privileged steps"; pstack shipping and babysit playbooks
  as reference.
- **A9 Always-on agents:** Robinson slides 3-4, 12, 14-22, 33-37 are an almost complete lecture outline: triggers, queue
  per conversation, sleep/wake VM, durable workflows, idempotency, memory files. Figures 10-8 slides 12, 14, 17 are
  borrowable with attribution.
- **A10 Autoresearch-style optimisation:** `pstack-playbook-hillclimb.md` is effectively an autoresearch protocol
  (frozen harness, stop predicate with iteration floor, decision log, revert on noise); pair with `benchmark-checklist`
  and `explain-the-number` ideas.
- **A11 Reflecting on your agent use:** "mine your own transcripts" (slide 12/13), `/correct`, `/reflect`,
  `/automate-me`, `retro`, and Robinson's "learn the fundamentals / delete the product" takeaways (slides 41, 45).

## Sources

- Local: `/tmp/tmsd/raw/week03/10-6-slides.pdf`, `/tmp/tmsd/raw/week03/10-8-guest-slides.pdf`,
  `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/syllabus.json`
- <https://github.com/cursor/plugins/tree/main/pstack> (README, skills/poteto-mode, playbooks, skills copied to
  artifacts/)
- <https://github.com/mattpocock/skills> (README, SCOPE.md, AGENTS.md, selected SKILL.md files)
- <https://browse.sh> and <https://browse.sh/skills/alltrails.com/search-trails-dsqvnx>
- Web search results on the guest talk: <https://lifeboat.com/blog/2026/10/stanford-cs146s-how-always-on-agents-work>,
  <https://x.ai/news/introducing-grok-bot>
- Artifacts (unchanged text copies) in `/home/nsde/workspace/dtu_mlops/research/cs146s_fall26/week03/artifacts/`;
  figures in `.../week03/figures/`.
