# Skill Benchmark: holoscan-module-lifecycle

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-module-lifecycle`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (9 positive, 1 negative)
- Dataset digest: `sha256:0ee39ef42e134668f0b253174d9f5a2d2878f5e20481a4ce100a1b77033ae054` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_220618_292_84bb157c0f97`
- Source digest: `sha256:fe8b733d04939ad422bfb14bdd943dba74cb5d0b82855b5da9736c0544e1386f` (skill-evaluator-source-tree/2)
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
| Overall | 90.4% — baseline ran, but no comparable score was available; uplift unavailable | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 90.0% → 100.0% (+10.0 points) |
| Correctness | 48.0% → 98.0% (+50.0 points) | 66.0% → 96.0% (+30.0 points) |
| Discoverability | 98.9% — baseline ran, but no comparable score was available; uplift unavailable | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 19.1% → 61.4% (+42.3 points) | 36.8% → 71.0% (+34.2 points) |
| Efficiency | 93.9% — baseline ran, but no comparable score was available; uplift unavailable | 84.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.1% → 90.2% (-5.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.2% → 87.6% (+2.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,506,797 | 982,422 | +524,375 | +53.38% | skill 10/10; base 10/10 |
| claude-code | holoscan-module-lifecycle-005 | 296,839 | 126,837 | +170,002 | +134.03% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-006 | 154,885 | 99,294 | +55,591 | +55.99% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-008 | 134,318 | 189,843 | -55,525 | -29.25% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-009 | 123,165 | 75,901 | +47,264 | +62.27% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-010 | 92,606 | 76,465 | +16,141 | +21.11% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-011 | 134,020 | 50,043 | +83,977 | +167.81% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-012 | 83,735 | 50,308 | +33,427 | +66.44% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-013 | 182,497 | 76,697 | +105,800 | +137.95% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-014 | 135,521 | 77,727 | +57,794 | +74.36% | skill 1/1; base 1/1 |
| claude-code | holoscan-module-lifecycle-015 | 169,211 | 159,307 | +9,904 | +6.22% | skill 1/1; base 1/1 |
| codex | All cases | 996,923 | 753,529 | +243,394 | +32.30% | skill 10/10; base 10/10 |
| codex | holoscan-module-lifecycle-005 | 69,543 | 92,906 | -23,363 | -25.15% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-006 | 29,992 | 68,940 | -38,948 | -56.50% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-008 | 153,175 | 72,742 | +80,433 | +110.57% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-009 | 124,320 | 83,455 | +40,865 | +48.97% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-010 | 82,501 | 92,139 | -9,638 | -10.46% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-011 | 82,868 | 73,648 | +9,220 | +12.52% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-012 | 62,004 | 38,922 | +23,082 | +59.30% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-013 | 150,773 | 85,928 | +64,845 | +75.46% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-014 | 149,819 | 88,494 | +61,325 | +69.30% | skill 1/1; base 1/1 |
| codex | holoscan-module-lifecycle-015 | 91,928 | 56,355 | +35,573 | +63.12% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,503,720 | 1,735,951 | +767,769 | +44.23% | skill 20/20; base 20/20 |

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
