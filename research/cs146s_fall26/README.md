# CS146S "The Modern Software Developer" (Stanford, Fall 2026): research notes

Notes on [themodernsoftware.dev](https://themodernsoftware.dev) (Mihail Eric, Fall 2026), collected to inform the
agentic modules (A-modules, see issues #618 and #682) of the DTU MLOps course. Each week has a `report.md` covering the
sessions, the main takeaways, and summaries of the readings and videos. Each report also includes chosen slide figures
and a mapping to the A-modules. Where the course or its readings ship reusable text artifacts (prompts, `SKILL.md`
files, factory configs), copies are in the week's `artifacts/` folder.

`syllabus.json` is the course's Fall 2026 syllabus as extracted from the site (topics, readings, sessions and links).

| Week                   | Topic                                 | Main takeaways                                                                                                                                                                                        |
| ---------------------- | ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [01](week01/report.md) | The internals of coding agents        | A coding agent is about 200 lines of loop code; tool docstrings become prompt text; system prompts are shrinking; the plan-mode and compaction prompts can be reused as templates                     |
| [02](week02/report.md) | Advanced context engineering          | RePPIT (Research, Propose, Plan, Implement, Test) as six small skills; LangWatch data on when to compact; MCP tool-design rules and "code mode"                                                       |
| [03](week03/report.md) | Agent skills and CLI                  | Skill descriptions act as context pointers; pstack's "correct" and "hillclimb" playbooks; Matt Pocock's skills; Lee Robinson's always-on agent architecture                                           |
| [04](week04/report.md) | Customizing your agent and repository | Instruction budget of roughly 150-200 instructions; keep CLAUDE.md/AGENTS.md short and use it as a router; anything "always" or "never" belongs in a hook; where each kind of instruction should live |
| [05](week05/report.md) | Agent-ready codebases                 | "If you can verify it, an agent can solve it"; the arithmetic for checking every step and for check speed; Factory's readiness pillars and levels; the Basis rules for AGENTS.md                      |
| [06](week06/report.md) | Agentic code review                   | Review with a different model family than the author; list what not to flag; set review depth by risk; cap review loops; build the reviewer's eval set from incident PRs                              |
| [07](week07/report.md) | Security                              | Little course material (guest talk only). Deterministic scanners inside the agent loop; LLM-only SAST is noisy; turn review comments into rules                                                       |
| [08](week08/report.md) | Background agents                     | "The laptop did six jobs"; keep credentials outside the sandbox; interrupt budget; how Stripe, Spotify, Ramp and Open SWE do it                                                                       |
| [09](week09/report.md) | The software factory                  | A `factory.yaml` blueprint with human gates; an adversarial reviewer on a different model; LLM judges that score every run; WarpBench cost per PR                                                     |
| [10](week10/report.md) | The AI-native team and the future     | LLM spend treated like infrastructure; model routing; supply-chain rules for agents; a "one-way door" test for human review; SlopCodeBench                                                            |

## Caveats

- Only weeks 1 and 2 have lecture transcripts. Everything else is based on slides, readings and public material.
- Guest talks with no slides or recording (Boris Cherny, Silas Alberti, Isaac Evans, Michele Catasta) are covered only
  from related public material, and each report says so.
- The Gemini video engine ran out of quota, so the YouTube readings were analysed from captions (and frames, where
  available) using the watch skill's local engine.
- Some readings could not be accessed: x.com posts behind a login wall, a `claude.ai` artifact, a paywalled Substack
  article, and Ramp's JavaScript-only blog post. Each report lists which ones.
- Slide figures and copied course prompts and skills come from gated course material (accessed through a newsletter
  sign-up). Check before publishing this folder.
