# Agent skills

Agent skills for building, running, and debugging Holoscan applications with
the Holoscan CLI, and for developing, packaging, and consuming Holoscan
Modules. Each directory is a self-contained skill: start with its `SKILL.md`
and load only the references it names.

| Skill | Use it for |
| --- | --- |
| [`holoscan-app-debug-build-run`](holoscan-app-debug-build-run/SKILL.md) | Diagnosing one concrete `holoscan` command, here or in a standalone Module or application, that fails, hangs, regresses, or returns wrong output |
| [`holoscan-app-lifecycle`](holoscan-app-lifecycle/SKILL.md) | Creating, porting, building, running, testing, linting, and benchmarking Holoscan applications, here or as standalone projects |
| [`holoscan-module-lifecycle`](holoscan-module-lifecycle/SKILL.md) | Developing and consuming external Holoscan Modules: scaffold, operators, demo applications, tests, Python bindings, DEB/WHEEL packaging, clean-consumer proof, and use in this repository's applications |

The skills are verified with `holoscan-cli` 5.1.0 on Python 3.12;
[`requirements.txt`](../requirements.txt) pins the CLI that this repository
uses. The `references/holoscan-cli-contract.md` file in each skill records the
CLI evidence they share.

## Validation and signing

Each skill's `evals/evals.json` holds its evaluation cases. After a skill
passes skill validation, its directory also carries the generated
`BENCHMARK.md`, `skill-card.md`, and `skill.oms.sig`. The signature covers the
skill's files, so do not edit or reformat a signed skill here. Change skill
content through validation, then copy the re-signed directory unchanged.
