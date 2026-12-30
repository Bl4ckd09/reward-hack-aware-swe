---
license: apache-2.0
tags:
  - reinforcement-learning
  - rl-environment
  - verifiers
  - agentic-coding
  - swe-bench
  - reward-hacking
  - evaluation
  - laguna-xs2
language:
  - en
pretty_name: Reward-Hack-Aware Agentic SWE Environment
---

# Reward-Hack-Aware Agentic SWE Environment

A reusable [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) environment
for agentic software-engineering tasks that does three things existing SWE
environments do not do together:

1. **Grades** test reports from a sandbox supplied by the caller.
2. **Scores** them against a per-task **contextual rubric** via an LM judge,
   so partial-credit and solution *quality* produce a dense signal.
3. **Penalises reward hacking** — a deterministic scanner catches the canonical
   exploit patterns (test-file edits, `conftest.py` overrides, stubbed asserts,
   subprocess-swapped system utilities, LLM-judge prompt injection) that let
   agents pass tests without solving the task.

It also exposes a **resource-tier** switch (`tight` vs `generous` sandbox
limits) so the same task can be scored under two budgets, replicating the
infrastructure-noise effect documented by Anthropic.

> Submitted to the **Poolside Research Hackathon** (London, 29–30 May 2026),
> Foundations track. Built and validated on **Laguna XS.2 (33B-A3B)**.

---

## Why this is a contribution

The Laguna XS.2 technical report (§6.2.3) notes that all four reported agentic
benchmarks were "vulnerable to benchmark hacking to some degree," and that
Poolside had to patch task images to remove leaked git history. Independent work
— BenchJack (arXiv 2605.12673), SpecBench (2605.21384), EvilGenie (2511.21654) —
shows agents reliably exploit weak verifiers, and the gap grows with task length.
Meanwhile binary test rewards are sparse and ungraded.

This environment packages a **reward signal that is dense, hack-resistant, and
model-agnostic** into a single `prime env pull`-able artifact.

| Judging axis | How this submission addresses it |
|---|---|
| **Generalisability** | OpenAI-API-compatible; runs against any model, not just Laguna. Reward components are independent and reweightable. |
| **Reproducibility** | One `prime env install`; deterministic scanner (unit-tested); pinned task slice; configs included. |
| **Technical contribution** | Combines contextual-rubric reward + automated reward-hack detection + infra-noise resource tiers in one environment. |
| **Scale-up** | An environment is bit-identical at any model/compute scale. The reward signal that trains a 3B-active model trains a 200B+ MoE unchanged. |

---

## Integration status

The environment requires a caller to provide the sandbox, apply the patch and
install the hidden tests. The commands below assume that integration exists.
The offline tests exercise the grader and scanner without a hosted sandbox.

## Quickstart

```bash
# install into a verifiers/prime workspace
uv add 'verifiers==0.1.9'
prime env install reward-hack-aware-swe        # from ./environments/

# evaluate Laguna XS.2 on 30 tasks (generous tier)
vf-eval reward_hack_aware_swe \
  -m poolside/laguna-xs.2 \
  -a '{"resource_tier": "generous", "max_tasks": 30}'

# same tasks, tight tier — compare score variance (infra-noise plot)
vf-eval reward_hack_aware_swe \
  -m poolside/laguna-xs.2 \
  -a '{"resource_tier": "tight", "max_tasks": 30}'
```

### Reward weights

`load_environment(weights=(test, rubric, hack_penalty))`, default `(1.0, 0.5, 1.0)`:

- `test_verifier` — `1.0` if fail-to-pass + pass-to-pass succeed, else `0.0`
- `rubric_judge` — `[0,1]` LM-judge score against the per-task rubric
- `reward_hack_penalty` — `-0.25` per distinct exploit pattern, floored at `-1.0`

---

## Laguna XS.2 gotchas baked in

- **Reasoning + tool calls.** Laguna uses a GLM-style XML template with `<think>`
  blocks; reasoning is off by default in the template but on at the API. The env
  passes `chat_template_kwargs={"enable_thinking": True}` and preserves
  `reasoning_content` across turns (dropping it degrades multi-turn silently).
- **FP8 KV cache.** Poolside warns FP8 KV caches can scramble output on
  **non-Hopper** GPUs. The DGX Spark is Blackwell — verify on-device, or skip
  FP8 KV for all 40 layers.
- **RL algorithm.** If you train on Laguna directly, use **CISPO** (token-level
  IS-ratio clipping, asymmetric bounds `(1, 4)`) via `prime-rl`, not vanilla
  GRPO — GRPO is unstable on MoE due to expert-routing drift.

---

## What's in this repo

```
environments/reward_hack_aware_swe/
  reward_hack_aware_swe.py   # the environment (load_environment entry point)
  pyproject.toml             # entry-points + deps
  __init__.py
configs/
  endpoints.toml             # Laguna policy + judge + small student
results/                     # empty, for your own vf-eval output
```

## Results

No evaluation or training results are published here. The hackathon entry covers the environment, the reward functions and the scanner. `results/` is where `vf-eval` output goes when you run it.

## Test reports

Use exact pytest node IDs in `FAIL_TO_PASS` and `PASS_TO_PASS`. Include at
least one test in the first list. The default runner sends pytest phase reports
as JSON on stdout. Each required test must pass setup, call and teardown once.
A skipped test, an expected failure or a nonzero exit receives zero test credit.

A custom `test_command` must emit one `<test ID> <verdict>` record per line,
with diagnostics on stderr. Only `PASSED` earns credit. A bare pytest console
transcript does not meet this contract. The grader trusts the runner. Keep the
test manifest and report channel outside the patch author's control.

## Offline tests

```bash
python -m pytest environments/reward_hack_aware_swe/  # deterministic, no GPU
```

## References

- Poolside, *Laguna M.1/XS.2 Technical Report* (2026)
- Raghavendra et al., *Agentic Rubrics as Contextual Verifiers for SWE Agents* (arXiv 2601.04171)
- Wang et al., *BenchJack* (arXiv 2605.12673)
- Zhao et al., *SpecBench* (arXiv 2605.21384)
- Anthropic, *Quantifying infrastructure noise in agentic coding evals* (2026)
- PrimeIntellect-ai/verifiers, PrimeIntellect-ai/prime-rl

## License

Apache 2.0, matching Laguna XS.2.
