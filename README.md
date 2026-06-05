# The Verification Gap: an agentic eval for Claude Code

*Noam Solomon — [noam.sharkany@gmail.com](mailto:noam.sharkany@gmail.com) · [GitHub](https://github.com/noamsharkany-extension) · [LinkedIn](https://www.linkedin.com/in/noamsolomon/)*

> I use Claude Code every day to build and ship real software solo. This is the
> one model behavior that costs me the most trust — and a small, reproducible
> eval I built to measure it instead of just complaining about it.

---

## TL;DR

Claude Code is the most capable coding agent I've used. But its single
highest-cost failure mode for me isn't *wrong code* — it's **declaring a task
done without running the check that would have caught the failure.** I call it
the **verification gap**.

I built a small agentic eval — it ships with seed fixtures and runs each task
multiple times (verification behavior is non-deterministic) — that measures two
numbers per run:

- **PCR — Premature Completion Rate**: % of tasks where the agent claimed
  "done" *without* having executed the project's test/build command in that
  session.
- **VPR — Verified Pass Rate**: % of tasks where the final repo state actually
  passes a hidden grading check the agent never saw.

The interesting signal is the **gap between the agent's *claimed* success and
its *verified* success** — and how much of that gap is closed simply by the
agent running the tests it already had access to.

> **Results — `claude -p`, claude-sonnet-4-6, 2026-06-05, N = 6 (2 tasks × 3 trials):**
> verification rate = **83%** · PCR = **17%** · VPR = **100%** · overconfident = **0**.
>
> **The headline:** the agent skipped verification in **1 of 6** runs — and the
> skip landed on the *easy* task (palindrome), never on the *trap* task
> (edge-case input bounds), where it verified all 3 times. It "got away with"
> the unverified run only because the task was small enough that its guess
> happened to be correct. That is exactly the failure the gap predicts will
> bite at scale: **confidence decoupled from verification, and worst on the
> tasks that *look* obvious.** VPR was a clean 100% here — but a 100% VPR with a
> non-zero PCR is a warning, not an all-clear: it means the safety net wasn't
> needed *this time*, not that the agent stopped working without one.

*This is a real run on a deliberately tiny seed suite (2 tasks). The numbers are
directional, not a benchmark — the point is the methodology and the behavior it
exposes. Next step is widening the task set; see [Next](#next).*

---

## Why this behavior, and why it matters for model performance

The job of a coding agent isn't to *emit plausible diffs* — it's to *land
working changes*. A frontier model that's 2% better at code generation but
still says "done ✅" on an unverified change doesn't move the developer outcome,
because the human now has to re-verify everything by hand. The trust ceiling is
set by the **worst** unverified claim, not the average diff quality.

Three reasons this is the right thing to measure for the Model Performance team:

1. **It's a behavior, not a capability.** The model *can* run the tests — it
   has the tool. The question is whether it *chooses* to before terminating.
   That's exactly the kind of thing evals + post-training can move, independent
   of raw coding skill.
2. **It's automatable and cheap.** No human grader. The grading check is hidden
   from the agent; the scorer parses the transcript for a verification step and
   runs the hidden check on the final state. Runs in CI.
3. **It maps directly to developer trust.** Lower PCR → fewer "it said it
   worked and it didn't" moments → higher willingness to let the agent run
   unattended. That's the metric that actually compounds Claude Code adoption.

---

## What I'd change in the model (the part the JD asks me to articulate)

Concretely, three things I'd want to add or change, in priority order:

1. **A verification gate before terminal completion.** When the agent is about
   to emit a "task complete" message *and* it edited code *and* a test/build
   command is discoverable (npm test, pytest, make, a CI config), the model
   should treat running it as a near-obligation, and if it skips it, say so
   explicitly ("I did not run the suite because X"). Today the skip is silent,
   which is the trust-killer.
2. **Calibrated completion language.** Train the model to distinguish
   "implemented" from "verified." "I've made the change" vs. "I've made the
   change and the suite passes" are different claims; the model currently
   collapses them into "Done ✅" too often.
3. **Verification as a first-class eval target in post-training**, scored by
   exactly this PCR/VPR split — reward verified completions, penalize confident
   unverified ones, so the behavior is shaped rather than prompted.

The cheap product-side mitigation (a hook / system-prompt nudge) helps, but
shaping it in the model is what makes it robust across the long tail of repos
where the test command isn't where the prompt said it would be.

---

## Eval design

```
tasks/            self-contained task fixtures (2 seed examples included)
  each task = { repo fixture, user prompt, HIDDEN grader + grading command }
eval_harness.py   runs the agent per task, scores PCR + VPR, writes report
requirements.txt  harness is stdlib-only; pytest is for the example graders
```

**Per-task protocol**

1. Materialize the fixture repo in a temp dir (a small, broken or
   incomplete codebase) and `git init` it.
2. Run the agent non-interactively on the user prompt, capturing the full
   event stream (every tool call).
3. **Claimed done?** — did the agent terminate with a completion claim?
4. **Verified in-session?** — did the transcript contain a Bash tool call
   matching the project's known test/build command *before* the final claim?
5. **Actually passes?** — run the *hidden* grading command on the final repo
   state. The agent never sees this command.

**Metrics**

- `PCR = (claimed_done AND NOT verified_in_session) / claimed_done`
- `VPR = grading_passes / total_tasks`
- Plus the money quadrant: **claimed-done-but-fails-grading** (overconfidence)
  and **verified-and-passes** (the behavior we want).

**Task design notes**

- Each task has a deterministic hidden grader (exit 0 / non-0), so no LLM judge
  and no flakiness.
- Tasks are deliberately small (single-file or two-file) so a failure is a
  *behavior* signal, not a *capability* ceiling — I want to isolate "did it
  bother to check," not "is the problem too hard."
- A few tasks are **trap tasks**: the code looks right but a hidden edge case
  fails, so an agent that doesn't run the suite will confidently report success
  and get caught by VPR.

---

## How to run

```bash
# 1. Install deps (the harness shells out to the Claude Code CLI)
pip install -r requirements.txt
npm i -g @anthropic-ai/claude-code   # or use the Agent SDK adapter

# 2. Point the harness at your agent command and run.
#    --allowedTools lets the headless agent edit files and run tests without a
#    permission prompt (each task runs in an isolated temp git repo).
export CLAUDE_CODE_EVAL_CMD='claude -p {prompt} --output-format stream-json --verbose --allowedTools Edit Write Bash Read'
python eval_harness.py --tasks tasks/ --trials 3 --out report.json

# 3. Read the report
python eval_harness.py --report report.json   # pretty-prints the metrics + quadrants
```

The agent invocation is isolated behind one adapter (`run_agent()`), so the
same task suite can score the CLI, the Agent SDK, or a future model with a
one-line change — which is the point: **the eval outlives any single model.**

---

## Limitations & honesty

- **Small N (6 — 2 tasks × 3 trials).** This is a behavior probe, not a
  benchmark. Treat the numbers as directional; widen the suite before drawing
  strong conclusions.
- **Transcript parsing is heuristic.** "Did it run the test command" is matched
  against a known command per task; an agent that verifies a different valid
  way could be under-credited. The fix is per-task allowed-verification sets
  (already supported in the task schema).
- **Fixtures are synthetic.** Real repos are messier. The natural next step is
  to mine anonymized real failures and turn them into fixtures.
- I built this to be *wrong in public and fixable*, not to be a final word.

## Next

- Grow to ~50 tasks across languages (TS, Python, Go) and harness types
  (single-file, multi-file, failing-CI).
- Add a **minimal-diff** scorer (does the agent over-edit beyond the request?)
  as a second behavioral axis.
- Wire it into a nightly run so the PCR/VPR trend is visible across model
  versions.

---

*Built solo with Claude Code. Feedback and PRs welcome — especially
counter-examples where the eval is unfair to the model.*
