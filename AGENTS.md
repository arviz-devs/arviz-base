# Agent instructions for arviz-base

ArviZ has an [AI usage policy](https://python.arviz.org/en/latest/contributing/ai_policy.html)
that covers all work in this repository. Read it before proposing changes. Do
not open issues or pull requests, post comments or mention maintainers on your
own. Report what you find to the person you are working with, who decides what
to submit and writes it up.

Prioritize problems that users hit when converting and handling the output of
real inference runs. Correctness, simplicity, compatibility and reviewer time
all count.

## Is this a bug?

- State what the function is documented to return and who is affected. Separate
  a wrong result on valid input from unsupported input, a deliberate convention
  and behaviour inherited from xarray.
- Reproduce it on current `main` through the public API, on the output of a real
  model. For a converter that means a real fit from the inference library, not a
  mock object or a hand-built stand-in for one. For everything else the example
  datasets from `load_arviz_data`, such as `centered_eight`, `radon` and
  `rugby`, are a good start.
- A failure on input built for the purpose is not enough evidence. Empty arrays,
  zero draws, object dtypes, duplicated coordinate values and resampling weights
  that are all zero or NaN rarely come out of a sampler. If nothing changes for
  the output of a real inference run, there is nothing to fix.
- Rank findings by what a user sees. Every statistic and plot is computed from
  what this package returns, so values that silently end up under the wrong
  variable, dimension or coordinate label matter most. An error raised on input
  nobody would pass matters least.
- The reference for a converter is the inference library itself. Compare the
  converted `DataTree` with what the library reports for the same fit, such as
  `fit.stan_variables()` in CmdStanPy or `mcmc.get_samples(group_by_chain=True)`
  in NumPyro, and report both.
- This package builds on xarray and inherits its rules for attributes,
  alignment, dtype promotion and file formats. Selecting one variable from a
  `Dataset` drops the `Dataset` attributes, for example, which is why `extract`
  only keeps the group attributes with `keep_dataset=True`. Check what xarray
  does on its own before calling something a bug here. Problems with reading or
  writing netCDF and Zarr files belong in xarray.
- A difference from ArviZ 0.x is not automatically a bug. Many are deliberate
  and listed in the
  [migration guide](https://python.arviz.org/en/latest/user_guide/migration_guide.html).
- Group and variable names follow the
  [InferenceData schema](https://python.arviz.org/en/latest/schema/schema.html).
  Default dimension names such as `theta_dim_0`, the `sample` dimension that
  `extract` creates and the `rcParams` defaults are conventions too. Which
  convention to follow is a maintainer decision, so raise it in an issue.
- Search open and closed issues and pull requests first. The problem may already
  be fixed, in progress or declined by a maintainer. Several open issues already
  have a pull request waiting for review, and a second one does not help.
- Keep to what this package owns. The converters here cover CmdStanPy, emcee,
  NumPyro and PyStan. PyMC and other libraries build the `DataTree` in their own
  code, so problems with their output belong there. Problems with a statistic or
  diagnostic belong in arviz-stats, and plotting problems in arviz-plots. The
  folder `src/arviz_base/example_data` is a git subtree of the
  `arviz_example_data` repository and is changed there, as the page on
  [updating the example data](docs/source/contributing/updating_example_data.md)
  explains. A private helper that misbehaves on input its public callers never
  pass is not broken.

## Is the fix worth its cost?

- Weigh the benefit to users against the added code, tests and maintenance. Do
  not add validation or branches for input that no sampler produces.
- arviz-stats, arviz-plots and the libraries that return a `DataTree` all build
  on what this package returns. A change to the name of a group, variable,
  dimension or coordinate, to a dtype, to the attributes or to an `rcParams`
  default changes what all of them see, even when the diff is small. The same
  holds for the fixtures in `arviz_base.testing`, which the arviz-plots tests
  use. Check how those callers use the function, and propose the change in an
  issue first.
- When a fix follows what an inference library exposes, convert what the
  library returns and nothing more. Do not add handling for sampler output you
  have not produced with the real library.
- Fix the cause in the layer where it lives instead of working around it in each
  caller. All converters build their groups with `dict_to_dataset`, so a problem
  with dimensions, coordinates or attributes is usually fixed there once.
- The package only requires NumPy, xarray, typing-extensions and lazy_loader.
  Do not add a required dependency, and do not import an optional library at
  module level.
- Group related findings into one report. A separate issue or pull request for
  each speculative failure costs more review time than it is worth.

Test a fix with one focused test of the failing workflow. It should fail without
the fix, take its expected value from an independent source such as the input
arrays or the inference library's own output, and sit next to the existing tests
for that function. When you report, give the user impact, the evidence and the
trade-offs briefly, and say which findings you set aside and why.

## Checks

- `tox -e check` runs the style checks, mypy and pylint, and `tox -e test` runs
  the tests in `tests/`. To run part of them, pass a path after `--`, for
  example `tox -e test -- tests/test_reorg.py`.
- Pytest treats warnings as errors, so a new warning on a tested path fails.
- The `.pyi` stub files are generated from the types in the docstrings with
  docstub. `tox -e check` regenerates them. When a signature or a documented
  type changes, include the regenerated stub and do not edit stubs by hand.
- CI also runs a `nightlies` job against pre-releases of NumPy and xarray, and a
  separate pipeline runs `external_tests/` against the real inference libraries.
  Converter tests live there and are skipped locally when the library is not
  installed. When you touch a converter, install its library and run the file
  with pytest, for example `pytest external_tests/test_numpyro.py`.
