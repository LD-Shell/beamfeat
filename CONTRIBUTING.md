# Contributing to beamfeat

Thank you for considering a contribution.

## Reporting problems and asking questions

Open an issue on the tracker. For suspected statistical problems — a
selector exceeding its nominal FDR, a guarantee claimed where an assumption
fails — please include a runnable snippet and, if possible, a trial count:
FDR statements are about expectations over repetitions, so a single run
exceeding the nominal level is not by itself a bug, but a measured mean over
trials that does is one, and we treat those as the highest-priority class of
issue.

## Support and governance

beamfeat is maintained by Olanrewaju M. Daramola
([@LD-Shell](https://github.com/LD-Shell)), who reviews every change and
makes the releases.

- **Questions and bugs.** Support is best effort: issues are usually
  answered within three weeks, and suspected statistical problems come first.
- **What is supported.** The latest release, on the Python versions and the
  oldest dependency stack that CI tests. Fixes go into the next release;
  earlier releases are not patched, but each stays installable from PyPI
  and archived on Zenodo.
- **How changes are decided.** By the maintainer, under the standards below:
  a new option ships only when measurements show it does better than the
  previous release on the cases it targets, and it is on by default only if
  it costs nothing measurable on real data. `CHANGELOG.md` lists every
  release's changes, and versions follow semantic versioning.
- **Contributions.** Pull requests are welcome. For anything larger than a
  fix, open an issue first, so that the measurement the change needs can be
  agreed before the work starts.

## Development setup

```bash
git clone https://github.com/LD-Shell/beamfeat
cd beamfeat
pip install -e ".[all]"
pytest -q          # full suite
ruff check src tests benchmarks
```

[`ARCHITECTURE.md`](ARCHITECTURE.md) maps the code: the stages of a fit and
of the search, what each module holds, and where a new operator, scorer,
selector or estimator parameter goes.

## Standards for changes

- **Statistical claims must be measured, not asserted.** Any change to
  `beamfeat.selection` needs calibration evidence: realised FDR against
  nominal over enough trials, and power on a planted-signal design. The
  existing tests in `tests/test_selection.py` show the expected form.
- **Docstrings state assumptions.** Every guarantee documents the conditions
  it holds under, and the code warns at runtime when they are visibly
  violated.
- **No silent failure paths.** If a procedure cannot deliver its guarantee,
  it must say so (see `fdr_controlled_`).
- **No upper version pins.** New floors must be verified by the
  `floor-versions` CI job.
- Tests accompany code; `pytest -q` and `ruff check` must pass.

## Scope

Feature construction operators, scorers, and selectors with stated
error-control properties are in scope. Heuristic selectors without a stated
guarantee are accepted only when clearly labelled as such in their docstring
and excluded from the default configuration.

## Documentation

- The site is built with MkDocs from `docs/`, and `mkdocs.yml` lists its
  pages in order. `docs/index.md` and `docs/changelog.md` include
  `README.md` and `CHANGELOG.md`, so those two are edited in place.
- The guide's examples show real outputs. When a change can alter what an
  example prints, run it again and paste the new output.
- The tutorials are generated. Edit `notebooks/build_notebooks.py`, run it,
  execute the notebooks it writes (for example with
  `jupyter nbconvert --to notebook --execute --inplace`), and copy them to
  `docs/notebooks/` with `python notebooks/build_notebooks.py --sync-docs`.
- `mkdocs build --strict` fails on a broken link or anchor.
- The Build your script page (`docs/build-your-script.md`) writes its
  scripts in the browser with `docs/javascripts/script-builder.js`, from the
  wording in `docs/hooks/script_builder.json`. The hook beside that file
  reads the parameters and their defaults, the names the operator, scorer
  and selector options accept, and the version from the installed beamfeat,
  so these follow a release unaided. A new parameter needs an entry in the
  wording file, or in its `left_out` with the reason, and a value in
  `ALTERNATIVES` in `tests/test_script_builder.py`; that test, which needs
  Node, names what is missing and prints an entry to start from. With
  `BEAMFEAT_SCRIPT_BUILDER_RUN=1` it also runs a set of the scripts on
  synthetic data (about ten minutes), as CI's `scripts` job does; that job
  also checks the scripts' layout against Black.

## Keeping up with dependencies

Three checks are meant to catch a dependency release that breaks beamfeat
before a user meets it:

- `ci.yml` also runs every Monday, its `scripts` job included, so the
  newest releases are tested even when nothing here has changed.
- `upcoming.yml` runs the suite and those scripts every Monday against the
  pre-releases and nightly builds of numpy, SciPy, scikit-learn and pandas.
  Its failures block no pull request and no release; they are notice of a
  change on its way.
- The suite fails on any `FutureWarning`, scikit-learn's channel for
  announcing a removal, and on a `DeprecationWarning` raised from beamfeat or
  its tests (`filterwarnings` in `pyproject.toml`), so a deprecated call is
  replaced while the old behaviour still works. A warning that a dependency
  raises about its own internals gets a narrow `ignore` entry naming its
  message, not a wider filter.

GitHub notifies the account that last changed a workflow's schedule when a
scheduled run fails. It also disables scheduled workflows after 60 days
without activity in the repository; they are re-enabled from the Actions tab.

## Releasing

The order matters; each step feeds the next.

1. Confirm a clean tree locally: `ruff check src tests benchmarks`,
   `pytest -q` (the 90% coverage floor is enforced in CI with
   `--cov=beamfeat --cov-fail-under=90`), and `mkdocs build` (needs the
   `docs` extra).
2. Bump `__version__` in `src/beamfeat/__init__.py` (the package version is
   read from it), add the release section to `CHANGELOG.md`, and update
   `version` and `date-released` in `CITATION.cff`.
3. Commit on a branch `feature/X.Y.Z`, push it, and open a pull request
   "Release X.Y.Z" against `main`. Wait for CI to pass on all jobs,
   including the Windows, macOS, oldest-stack, notebook and scripts jobs.
   Then fast-forward `main` to the branch and push it, so the release
   commit itself is on `main`:

   ```bash
   git checkout main && git merge --ff-only feature/X.Y.Z && git push origin main
   ```

   GitHub marks the pull request merged once `main` holds its commits.
4. Tag the release commit and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "beamfeat X.Y.Z"
   git push origin vX.Y.Z
   ```

   The tag triggers `release.yml`, which runs the CI suite again, builds
   and checks the distributions, and publishes them to PyPI through trusted
   publishing (the `pypi` environment). Do not upload with `twine` by hand.
5. Create the GitHub release from the tag, with the changelog section as
   its notes. Zenodo archives each GitHub release automatically under the
   concept DOI already in `CITATION.cff` and the README badge. Zenodo takes
   the record's metadata from `.zenodo.json`, not from `CITATION.cff`: keep
   the title, author, licence and keywords of the two files the same.
   `.zenodo.json` also links the TMLR paper, which Zenodo would not take
   from `CITATION.cff`'s `preferred-citation`.
6. conda-forge: once the release is on PyPI, the bot of
   [`conda-forge/beamfeat-feedstock`](https://github.com/conda-forge/beamfeat-feedstock)
   opens a pull request there that bumps the version. Check its `run`
   requirements against `pyproject.toml`'s dependencies before merging it,
   and give `recipe/recipe.yaml` here the same `version` and `sha256`.
