# Week 7: Security

**Caveat up front: the course material for this week is thin.** The syllabus lists only three topics (SAST/SCA and
dependency/secret-leak vulnerabilities; prompt injection and agent-specific attack surfaces; agent-assisted triage and
remediation). It lists no slides, readings or transcripts. Tuesday 11/3 was a university holiday, and Thursday 11/5 is a
guest talk by Isaac Evans (CEO and co-founder of Semgrep). Nothing from that lecture was available. This report
therefore uses the three listed topics plus public material by Evans and Semgrep: one 49-minute podcast interview
(watched via captions and frames) and several Semgrep blog posts. Treat it as a proxy for what the lecture probably
argues, not as a record of what was taught. Much of the Semgrep material is vendor marketing, and its numbers are
vendor-reported.

## Sessions

- **Tue 11/3:** No class (holiday).
- **Thu 11/5, Isaac Evans (Semgrep):** There are no slides or transcript. The syllabus topics suggest three themes, and
  Evans's public statements cover all of them (see below). I found no public recording of this specific lecture.

### Proxy: what Evans argues publicly

Source: The Application Security Podcast, "Isaac Evans - AppSec in the Age of AI"
(<https://www.youtube.com/watch?v=JKWChbTnkq0>). The captions were German auto-captions, so quotations are paraphrased.

- **CI is losing its status as the central security checkpoint.** Two things replace it. The first is deep background
  jobs: frontier "Mythos-class" models run for days or weeks of compute per codebase, hunting for vulnerabilities. Evans
  suggests also testing with the models attackers actually have today, such as DeepSeek, because they do not find the
  same bugs. The second, and the bigger opportunity, is putting security inside the coding agent's loop.
- **Security checks as a generate-and-test loop.** Semgrep ships a plugin for Cursor, Claude Code and Codex. It is
  reportedly their fastest-growing product. A scan takes under a second, so the agent can be told "that does not have
  the security properties we want, regenerate" until it passes. Evans says one or two regenerations usually suffice, not
  thousands. He likens it to test-driven development for security.
- **Deterministic checks beat prompting for known rules.** Examples are CVE lookups for dependencies (a model's training
  cutoff means it does not know yesterday's CVE), company-specific secret patterns, and dependency policy such as "do
  not add a package published yesterday with 3 stars". Checking these with a tool is cheaper and faster than asking a
  model.
- **Closing the loop from review to rules.** Internally, whenever an LLM review comment appears in CI, they ask the LLM
  to also write a Semgrep rule that would have prevented it. Good rules are then promoted into the org-wide
  code-generation loop.
- **Token slot machine.** Throwing more tokens at review ("shift right") does not give trustworthiness. Evans is more
  optimistic about constraining generation. With a verifiable oracle (a working exploit, passing tests, type checks)
  agents are excellent. He says context management matters enormously: teams with a context-steering tool found about
  10x more CVEs than teams that just pointed Mythos at a repo.
- **Role of the security engineer.** The role shifts to managing a fleet of virtual security agents, teaching the model
  the company's risk trade-offs, and handling the odd exceptions. Evans notes that LLMs find the fastest fix, not the
  simplest, and complexity is the enemy of security.
- **Trust and supply chain.** He notes that models are the most opaque binaries ever and cites Anthropic research that
  roughly 250 poisoned training examples can backdoor a model regardless of size. He treats agent-generated code as more
  trustworthy than an agent acting as the code at runtime, because generated code is inspectable and deterministic. He
  warns that vibe-coded apps from non-engineers will bring a wave of cleanup.

## Golden nuggets

1. **Put a sub-second deterministic scanner inside the agent loop.** Fast enough means the agent can regenerate until it
   passes. Semgrep reports findings raised inside the agent were fixed 36% of the time, against 10% for PR comments. P75
   time-to-fix was 33 minutes in the agent, 21 hours on a PR and about 30 days for a full scan (Semgrep blog, vendor
   numbers).
2. **LLM-only vulnerability scanning is noisy and non-deterministic.** Semgrep ran Claude Code (Sonnet 4) and Codex
   (o4-mini) on 11 Python web apps (about 800k lines). Claude Code reported 46 true positives out of about 330 (14%) and
   Codex 21 (18%). Repeating the same IDOR prompt gave 3, 6 and 11 findings with only partial overlap. Rule of thumb:
   treat LLM findings as leads, repeat runs, deduplicate, and validate dynamically.
3. **Per-class variance is huge.** Codex found 0 true positives for IDOR, SQL injection and XSS, but 47% for path
   traversal. Injection bugs need inter-procedural taint tracking, which models lose through context rot and compaction.
   Pair models with deterministic program analysis.
4. **Give agents verifiable oracles.** Evans's Firefox example: "do not stop until you control the instruction pointer".
   Tasks with a mechanical success check suit agents, and "is this code secure?" does not have one.
5. **Turn every review finding into a rule.** The prompt addition "also write a rule that would have prevented this"
   converts one-off review comments into permanent guardrails in the generation loop.
6. **Instruction files as supply-chain policy.** Agent policy such as "no dependency under N days old or N stars" is
   enforceable in a way human policy documents never were. Pair it with a hook or scanner so it does not rely on the
   model's compliance.
7. **Agent attack surface is scannable.** Semgrep ships rule packs for prompt injection, unrestricted tool use, and
   malicious patterns in agent skill files (credential access, command execution, persistence, exfiltration). The
   numbers it states are 27 AI Security rules, 122 Agent Skills rules and 186 Shadow AI rules, and the packs are mapped
   to OWASP LLM Top 10 items (LLM01, 02, 05, 06, 07).
8. **Harness coverage failure.** A customer's LLM harness missed 14 known vulnerabilities, 9 of them behind endpoints it
   never discovered, because the agent followed the first path it found. Lesson: enumerate entry points
   deterministically and feed them to the agent.
9. **Persistent context beats a bigger model.** Semgrep claims a small model with a stored map of entry points, auth
   checks and past triage decisions beat a larger model without it. One customer closed 47% of an SSRF backlog after
   adding two memories about internal service behaviour. Treat as vendor claims, but the pattern (store triage decisions
   as memory) is cheap to copy.
10. **Roll out blocking gradually.** Semgrep recommends an observe-only mode before enforcement.
11. **Review AI fixes.** Semgrep observed wrong fixes, such as double-escaped HTML that broke working code.

## Readings and videos

No readings were assigned. Public material I used:

- **Podcast, "AppSec in the Age of AI" (49 min).** Watched through the local engine (German auto-captions plus 8 sparse
  frames). The frames are a talking-head recording with no diagrams, so I included no figures. Content is summarised
  above. Worth keeping: the "scan inside the agent loop" argument and the review-to-rule feedback loop.
- **Semgrep, "Finding vulnerabilities in modern web apps using Claude Code and OpenAI Codex" (Sept 2025).** A small,
  honest benchmark with exact prompts: a "core developer" persona, one vulnerability class per run, SARIF output, and
  `--dangerously-skip-permissions`. About $114 of Claude Code spend for the main run. It is a good template for a
  student exercise on measuring an agent's false-positive rate.
- **Semgrep, "Don't Point a Model at the Codebase and Call It AppSec" and "Getting Ready for Mythos with Semgrep"
  (2026).** Vendor posts describing their program-analysis engine, MCP server, Guardian plugin (MCP server plus hooks
  plus skills) and rule packs. Useful for the architecture, not for the numbers.
- **Semgrep Secure 2026 keynote page.** The keynote featured Evans, but the page has no embedded recording that I could
  find, so I did not watch it.
- Not accessed: the actual Thursday lecture; no slides, readings or recording were available.

## Relevance to the DTU MLOps agentic modules

- **A2 Agent safety:** Evans's framing (models as opaque binaries, generated code is more trustworthy than an agent
  acting as runtime code) fits a module intro. The Semgrep agent-skill and prompt-injection rule categories (credential
  access, command execution, persistence, exfiltration) make a concrete checklist for reviewing a skill before
  installing it. Also the point that tool permissions should never exceed the human user's.
- **A4 Reproducible skills:** scan skill files for the malicious patterns listed above before sharing them.
- **A5 Simple evaluations:** borrow the Semgrep Claude Code/Codex benchmark design (fixed prompt, SARIF output,
  true-positive rate per bug class, repeated runs to show non-determinism).
- **A6 Agent review bot:** the "review comment becomes a rule" loop, and the finding that triage decisions stored as
  memory improve later runs.
- **A7 MCP servers:** Semgrep's MCP server (search, triage, fix, dry-run policy) is an example of a security MCP server
  to demo.
- **A1 Set up a coding agent / A8 Agent-assisted deployment:** hooks that run a fast scanner on each file write;
  observe-first rollout.
- **A11 Reflecting on your agent use:** the "token slot machine" critique and the oracle principle.
- No real connection found to A3, A9 or A10, other than that background deep-scan jobs are a loose example of A9.

## Sources

- Syllabus: /home/nsde/workspace/dtu_mlops/research/cs146s_fall26/syllabus.json (element 6)
- <https://www.youtube.com/watch?v=JKWChbTnkq0> (transcript saved at
  /tmp/tmsd/raw/week07/evans_appsec_podcast_transcript_de_autocaptions.txt)
- <https://semgrep.dev/blog/2025/finding-vulnerabilities-in-modern-web-apps-using-claude-code-and-openai-codex>
- <https://semgrep.dev/blog/2026/agentic-appsec-platform-vs-prompting-a-model/>
- <https://semgrep.dev/blog/2026/getting-ready-for-mythos-with-semgrep>
- <https://semgrep.dev/events/semgrep-secure-2026-virtual-keynote>
