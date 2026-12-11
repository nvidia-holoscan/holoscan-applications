# Skill Benchmark: holoscan-module-lifecycle

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-module-lifecycle`
- Validation status: `passed`
- Evaluation date: 2026-12-11
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (9 positive, 1 negative)
- Dataset digest: `sha256:0ee39ef42e134668f0b253174d9f5a2d2878f5e20481a4ce100a1b77033ae054` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261211_210055_1457_a3717bb97113`
- Source digest: `sha256:6714eca6dd466354d33a9f8b7bda2665100e2bff291b67ce56c46a17a2492ab9` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| holoscan-module-lifecycle | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-module-lifecycle | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-module-lifecycle | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-module-lifecycle | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-module-lifecycle | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `holoscan-module-lifecycle`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 92.7% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Security | 100.0% → 100.0% (±0.0 points) | Not available |
| Correctness | 48.0% → 98.0% (+50.0 points) | Not available |
| Discoverability | 98.9% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Effectiveness | 16.3% → 73.0% (+56.7 points) | Not available |
| Efficiency | 93.6% — baseline ran, but no comparable score was available; uplift unavailable | Not available |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.3% → 90.9% (-5.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,388,863 | 1,000,850 | +388,013 | +38.77% | skill 10/10; base 10/10 |
| claude-code | holoscan-module-lifecycle-005 | 177,343 | 212,149 | -34,806 | -16.41% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-006 | 151,490 | 75,116 | +76,374 | +101.67% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-008 | 135,193 | 156,914 | -21,721 | -13.84% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-009 | 129,005 | 74,564 | +54,441 | +73.01% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-010 | 92,814 | 75,821 | +16,993 | +22.41% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-011 | 119,818 | 74,964 | +44,854 | +59.83% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-012 | 84,048 | 50,456 | +33,592 | +66.58% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-013 | 149,452 | 77,909 | +71,543 | +91.83% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-014 | 136,748 | 103,555 | +33,193 | +32.05% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-015 | 212,952 | 99,402 | +113,550 | +114.23% | skill 1/1; base 1/1 |
| codex | All cases | 1,111,359 | 628,826 | +482,533 | +76.74% | skill 10/10; base 10/10 |
| codex | holoscan-module-lifecycle-005 | 88,988 | 71,653 | +17,335 | +24.19% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-006 | 30,068 | 55,238 | -25,170 | -45.57% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-008 | 213,671 | 30,204 | +183,467 | +607.43% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-009 | 124,409 | 71,690 | +52,719 | +73.54% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-010 | 79,140 | 40,706 | +38,434 | +94.42% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-011 | 78,252 | 110,275 | -32,023 | -29.04% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-012 | 113,769 | 104,514 | +9,255 | +8.86% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-013 | 116,215 | 54,668 | +61,547 | +112.58% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-014 | 180,066 | 35,156 | +144,910 | +412.19% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-015 | 86,781 | 54,722 | +32,059 | +58.59% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,500,222 | 1,629,676 | +870,546 | +53.42% | skill 20/20; base 20/20 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 10 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- Schema & Repository Governance: Found skill manifest: SKILL.md
- Semantic Version Validation: No semantic version label present; resource will use commit-hash history (opting back out of an existing label is allowed)
- Security Scan: No security vulnerabilities detected (secrets, API keys, credentials)
- PII Scan: Scanning 5 files for PII
- Code Integrity & Hygiene: Checking 5 markdown files for dead links
- Unicode Smuggling Detection: No invisible Unicode characters detected in 5 file(s)
- QUALITY: Score: 100.0/100 (Grade: A)
- SCRIPT_LINT: No scripts/ directory found
- Context Deduplication: Collected 5 file(s)
- Inter-Skill Deduplication: Parsed skill 'holoscan-module-lifecycle': 195 char description
- AGENT_EVAL: Tier 3 evaluation complete: verdict PASS; best agent claude-code

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
