# Skill Benchmark: holoscan-module-lifecycle

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-module-lifecycle`
- Validation status: `passed`
- Evaluation date: 2026-12-12
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (9 positive, 1 negative)
- Dataset digest: `sha256:0ee39ef42e134668f0b253174d9f5a2d2878f5e20481a4ce100a1b77033ae054` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261211_235854_292_60a42083a2ac`
- Source digest: `sha256:23c6c642feeaf90ae90f28ddefbf3b261c1b710e5137db8328089e7c16c52789` (skill-evaluator-source-tree/2)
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
| Overall | 91.9% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Security | 100.0% → 100.0% (±0.0 points) | Not available |
| Correctness | 48.0% → 98.0% (+50.0 points) | Not available |
| Discoverability | 98.9% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Effectiveness | 18.9% → 68.0% (+49.1 points) | Not available |
| Efficiency | 94.4% — baseline ran, but no comparable score was available; uplift unavailable | Not available |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.2% → 90.9% (-5.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,467,834 | 927,444 | +540,390 | +58.27% | skill 10/10; base 10/10 |
| claude-code | holoscan-module-lifecycle-005 | 145,872 | 128,080 | +17,792 | +13.89% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-006 | 183,417 | 99,895 | +83,522 | +83.61% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-008 | 134,062 | 165,854 | -31,792 | -19.17% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-009 | 161,268 | 76,319 | +84,949 | +111.31% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-010 | 92,897 | 76,269 | +16,628 | +21.80% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-011 | 118,699 | 25,548 | +93,151 | +364.61% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-012 | 84,101 | 50,349 | +33,752 | +67.04% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-013 | 155,452 | 76,684 | +78,768 | +102.72% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-014 | 218,345 | 77,735 | +140,610 | +180.88% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-015 | 173,721 | 150,711 | +23,010 | +15.27% | skill 1/1; base 1/1 |
| codex | All cases | 944,596 | 697,874 | N/A | N/A | skill 10/10; base 9/10; Baseline token coverage is incomplete (9/10 attempts). Some token counters are missing. |
| codex | holoscan-module-lifecycle-005 | 72,414 | 102,471 | -30,057 | -29.33% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-006 | 29,894 | 54,522 | -24,628 | -45.17% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-008 | 178,390 | N/A | N/A | N/A | skill 1/1; base 0/1; Baseline token coverage is incomplete (0/1 attempts). Some token counters are missing. |
| codex | holoscan-module-lifecycle-009 | 97,332 | 86,107 | +11,225 | +13.04% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-010 | 74,913 | 40,742 | +34,171 | +83.87% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-011 | 78,580 | 105,826 | -27,246 | -25.75% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-012 | 57,720 | 66,037 | -8,317 | -12.59% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-013 | 113,929 | 85,454 | +28,475 | +33.32% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-014 | 149,411 | 101,374 | +48,037 | +47.39% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-015 | 92,013 | 55,341 | +36,672 | +66.27% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,412,430 | 1,625,318 | N/A | N/A | skill 20/20; base 19/20; Baseline token coverage is incomplete (19/20 attempts). Some token counters are missing. |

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
