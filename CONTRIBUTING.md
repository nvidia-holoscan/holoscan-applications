# Contributing to Holoscan Applications

Contribute an application, improve an existing one, or help maintain the shared
tooling and documentation. Fork this repository, make your changes on a branch,
and open a pull request with signed-off commits.

## What belongs here

Applications are end-to-end pipelines that own their source, application-specific
operators, tests, and data preparation. Related contributions belong in:

- [Holoscan Tutorials](https://github.com/nvidia-holoscan/holoscan-tutorials)
  for development walkthroughs.
- [Holoscan Benchmarks](https://github.com/nvidia-holoscan/holoscan-benchmarks)
  for benchmarks and measurement tools.
- Independent project repositories for reusable operators and Holoscan Modules;
  see the [Create a Module tutorial](https://github.com/nvidia-holoscan/holoscan-tutorials/tree/main/tutorials/holoscan-modules/create-a-module).
- [Holoscan CLI](https://github.com/nvidia-holoscan/holoscan-cli) for CLI changes
  and the metadata schema.
- [Holoscan SDK issues](https://github.com/nvidia-holoscan/holoscan-sdk/issues)
  for SDK bugs and feature requests.

## Before you contribute an application

Holoscan Applications accepts applications from NVIDIA teams and external
contributors. We filter each contribution request on a case-by-case basis to
consider ecosystem and business relations. When we choose to accept a
contribution, we ask that the contributing team commits to maintaining a high
software quality bar. In many or most cases we will recommend that you develop
and maintain your application in a standalone repository instead.

Contributing an application here means:

- You have tests and continuous integration (CI) in place before your first
  contribution. NVIDIA teams must coordinate their application's SDK, GPU, and
  hardware needs with the maintainers before opening a pull request. External
  contributors must show that CI already builds and tests the application, for
  example with passing runs in their own repository.
- You are responsible to maintain the application after it merges. Please name
  its maintainers in the pull request, and fix CI failures and SDK
  incompatibilities as they arise.

Applications that are no longer maintained may be deprecated and removed at
any time.

## Development setup

Install the pinned repository tools as described in
[Getting started](README.md#getting-started); `requirements.txt` includes the
Holoscan CLI and the lint tools. Then, from the repository root:

```bash
holoscan lint
```

Run `holoscan lint` before submitting changes. It runs the same pre-commit hooks
as CI, including formatting, metadata, license, and internal-reference checks.
Formatters may update files; review their changes before committing. Optionally,
run `pre-commit install` to enable the hooks at commit time.

Application builds and tests also need the SDK, hardware, and dependencies
documented in the application's README. See the repository
[build and run instructions](README.md#build-and-run) and the
[CI guide](docs/ci.md#developer-commands) for additional test tools and commands.

## Adding or updating an application

Keep the application's source, custom operators, `metadata.json`, README, tests,
and data-preparation scripts together under `applications/<name>/`.
Use [Endoscopy Tool Tracking](applications/endoscopy_tool_tracking/) as an
example of the repository conventions.

- Describe supported SDK versions, platforms, hardware, dependencies, data
  preparation, build/run modes, and test commands in the application's README.
  Link the license terms for separately downloaded models and datasets.
- Define the application and its supported modes in `metadata.json`, keeping
  requirements consistent with the README. Check discovery with `holoscan list`
  and `holoscan modes <application>`.
- Register new applications with `add_holoscan_application(<name>)` in
  [applications/CMakeLists.txt](applications/CMakeLists.txt), in alphabetical
  order. Keep application-specific build logic in the application's directory.
- Register tests through CTest. Keep SDK-free tests outside language-specific
  dependency scopes so hosted CI can run them. See the
  [hosted test conventions](docs/ci.md#application-tests-on-hosted-runners).
- Provide a finite, headless, noninteractive `ci` mode when possible. It may
  require the SDK and GPU, but must not require external datasets, attached
  devices, a display, or external services. Follow the
  [CI mode contract](docs/ci.md#application-owned-ci-mode).

Shared CI discovers applications automatically; adding one does not require
application-specific changes to the workflow or CI driver.

## Testing and review

Open a draft pull request if you want early feedback. Before requesting review:

- Run `holoscan lint` and the tests relevant to your changes; required CI checks
  must pass.
- For application changes, report the SDK version, platform and hardware, exact
  test commands, and results in the pull request. Use
  `holoscan test <application> --local` and, when defined,
  `holoscan run <application> ci --local`, with the application's documented
  options. State any tests you could not run.
- Explain the change and obtain a maintainer's approval before merging.

Hosted CI runs SDK-free application tests and validates CLI command construction
with dry runs. It has no SDK or GPU and does not establish that an application
builds or runs with the SDK. A separately configured SDK/GPU job runs on `main`,
not on pull requests; a skipped job provides no runtime validation. See the
[CI guide](docs/ci.md) for coverage and local verification commands.

## Security-sensitive steps

If an application requires privileged containers, host device or kernel changes,
open network ports, or downloads without checksums, explain the risk in its
README before the relevant step and update the
[security threat model](SECURITY.md#threat-model).

Report vulnerabilities through [SECURITY.md](SECURITY.md#reporting-a-vulnerability)
instead of opening a public issue or pull request.

## Squash merging (maintainers)

Use **Actions → Squash merge with bot assistance → Run workflow** on `main`,
enter the PR number, and run it when the PR is approved and its checks pass.
This performs the squash merge using GitHub's default message, replacing bot
`Co-authored-by:` prefixes with `Assisted-by:` in the final trailer block.
Human co-authors, sign-offs, and earlier message text (including quoted examples)
stay unchanged. It does not modify the standard **Squash and merge** button.

Detection recognizes `[bot]` identities, GitHub noreply accounts whose account
type is `Bot`, and the AI addresses `noreply@anthropic.com` and
`noreply@openai.com`. Noreply addresses containing a numeric account ID are
looked up by that stable ID, so renamed accounts still resolve correctly;
legacy addresses without an ID are looked up by username. Lookup failures stop
the merge. Other identities are preserved; names alone are not used to guess
whether someone is a bot. Merge queues are not supported because they do not
preserve a custom merge message.

One-time setup: install a dedicated GitHub App on this repository with
**Contents: write** and **Pull requests: read**. Also grant **Workflows: write**
if it will merge PRs that change workflows. Store its App ID as repository
variable `MERGE_APP_ID` and its private key as secret `MERGE_APP_PRIVATE_KEY`.
Keep the App subject to the existing review and check requirements, without
rule-bypass access. An App token allows the merge to trigger normal CI on
`main`; the workflow does not fall back to `GITHUB_TOKEN`.
See [GitHub's App authentication setup](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/making-authenticated-api-requests-with-a-github-app-in-a-github-actions-workflow).

To preview without merging, authenticate `gh` and run:

```bash
python3 .github/scripts/squash_merge.py --repo nvidia-holoscan/holoscan-applications --pr 123
```

## Sign off your commits

We require that all contributors sign off on their commits. This certifies that
the contribution is your original work, or you have rights to submit it under
the same license, or a compatible license.

Any contribution containing commits that are not signed-off will not be accepted.

Every contribution commit must include a `Signed-off-by` trailer. Add it with:

```bash
git commit -s -m "Describe your change"
```

This appends a trailer using your configured Git name and email address:

```text
Signed-off-by: Your Name <your@email.com>
```

The sign-off certifies the
[Developer Certificate of Origin](https://developercertificate.org/): you have
the right to submit the contribution under the repository's
[Apache 2.0 license](LICENSE).

### Full text of the DCO

The certificate below is also published at <https://developercertificate.org/>.

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
