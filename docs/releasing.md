# Releasing

A tag on `main` makes a release. GitHub builds the package, checks it and publishes it; no
file comes from the machine of a developer.

## Steps

1. Test the commit with [Metal and the published weights of GPT-2](testing.md), which GitHub
   does only in part:

   ```sh
   tools/validate.sh build --require-metal
   (cd proof && lake build && python3 check.py)
   export SCONEML_METAL_CHECKER="$PWD/proof/.lake/build/bin/sconeml-proof"
   opam exec --set-switch --switch sconeml -- tools/validate-ocaml.sh build --require-metal
   ```

2. Turn the version in development into a release, and merge the change as a pull request:

   ```sh
   tools/version.py release
   ```

   It writes the date into the [changelog](../CHANGELOG.md) and the number into all files that
   name it. The changelog becomes the text of the release; `tools/version.py notes 0.10.0`
   shows it. The C header and the OCaml interfaces are copied to `test/abi/released*`, and the copies of
   the release before to `test/abi/previous*`. The tests compare all of them, so they fail if the
   release has [lost a function](compatibility.md#how-the-tests-compare-versions).

3. Tag the merged commit:

   ```sh
   git fetch origin
   git tag v0.10.0 origin/main
   git push origin v0.10.0
   ```

4. Begin the next version, as another pull request:

   ```sh
   tools/version.py develop 0.11.0
   ```

Between steps 2 and 3 the [install guide](install.md) of `main` already names the new package.

## Release candidates

Before a version that promises more than the last one, such as 1.0, a candidate shows whether it holds.
The steps are the same, but step 2 is

```sh
tools/version.py release --candidate
```

This makes `1.0.0-rc.1` from `1.0.0-dev`, and `1.0.0-rc.2` the next time. In opam the first one is
`1.0.0~rc.1`, which comes before `1.0.0`. The section of the changelog belongs to the candidate, and step 4
begins `1.0.0` again. GitHub shows it as a prerelease. The install guide and the Readme keep naming the
latest release, and the text of the candidate has the address of its package. The tests of
[compatibility](compatibility.md) compare with the candidate from then on. Candidates of 1.0.0, and then 1.0.0
itself, also write the interfaces to `test/abi/1.0`. No later version changes these files.

## What the tag starts

The workflow `Release` has four jobs. Nothing is public before the last one:

| Job | Work |
| --- | --- |
| Version and notes | The tag belongs to the version, all files agree, what [version 1.0 fixed](compatibility.md#how-the-tests-compare-versions) is as in its tag, the commit is part of `main`, and the version is not released yet |
| Linux | All [Linux tests](tensor-program-cli.md#linux), also with [sanitizers](testing.md#sanitizers) |
| Package for Apple silicon | `tools/package.sh`, then `tools/validate-package.sh` with Metal and Lean, which also builds the checker of the package and replays the evidence of a run, then the [checked plans](verified-plans.md) with the library of the package |
| Publish | The release with the package, its SHA-256 and the notes; then a download from its public address |

GitHub is sometimes short of Macs. A job that gets none within 15 minutes is cancelled, and
"Re-run failed jobs" on the page of the run tries again; finished jobs are kept. If something
else is wrong, delete the tag, correct `main` and tag again. A published version stays as it
is: a correction gets a new number.

Pull requests that touch the package compare the versions, and build and check the package.
So does the workflow when it is started by hand. Neither publishes anything.

## The version

The number stands in the C++ header, the Dune project, a test, the readme, the install guide
and the changelog. `tools/version.py check` compares them, and CTest runs it as
`version_contracts`. Between releases the version is one such as `0.11.0-dev`, in opam
`0.11.0~dev`, and the install guide names the latest release.
