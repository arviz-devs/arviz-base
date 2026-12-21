<a id="v1.4.0"></a>
# [v1.4.0](https://github.com/arviz-devs/arviz-base/releases/tag/v1.4.0) - 2026-12-21

## What's Changed

### New Features

* Add prior_predictive_observed entry by [@aloctavodia](https://github.com/aloctavodia) in [#253](https://github.com/arviz-devs/arviz-base/pull/253)
* Add log_prior extraction to from_cmdstanpy by [@YashAnand69](https://github.com/YashAnand69) in [#232](https://github.com/arviz-devs/arviz-base/pull/232)

### Maintenance and bug fixes

* Keep DataArray inputs as is in from_dict and dict_to_dataset by [@raashish1601](https://github.com/raashish1601) in [#231](https://github.com/arviz-devs/arviz-base/pull/231)
* Drop tox-gh-actions from the test CI by [@jordandeklerk](https://github.com/jordandeklerk) in [#240](https://github.com/arviz-devs/arviz-base/pull/240)
* Stack each variable on its own in dataset_to_dataarray by [@anishmehta24](https://github.com/anishmehta24) in [#238](https://github.com/arviz-devs/arviz-base/pull/238)
* Fix mutation of unnamed `DataArray` in `convert_to_datatree` by [@Sh3720](https://github.com/Sh3720) in [#250](https://github.com/arviz-devs/arviz-base/pull/250)
* Accept list inputs in ndarray_to_dataarray and dict_to_dataset by [@sohailshk](https://github.com/sohailshk) in [#248](https://github.com/arviz-devs/arviz-base/pull/248)
* Deprecate xarray_to_ndarray by [@aloctavodia](https://github.com/aloctavodia) in [#254](https://github.com/arviz-devs/arviz-base/pull/254)
* Fix incorrect installation instructions by [@Cherith1222](https://github.com/Cherith1222) in [#234](https://github.com/arviz-devs/arviz-base/pull/234)
* Fix the external cmdstanpy tests on cmdstanpy 2 by [@jordandeklerk](https://github.com/jordandeklerk) in [#241](https://github.com/arviz-devs/arviz-base/pull/241)
* Respect num_samples and normalize weights in weighted extract by [@parth-patel010](https://github.com/parth-patel010) in [#237](https://github.com/arviz-devs/arviz-base/pull/237)
* Avoid changing input sample dimensions in extract by [@AryanRG](https://github.com/AryanRG) in [#239](https://github.com/arviz-devs/arviz-base/pull/239)
* Set sample_dims attribute in extract by [@aloctavodia](https://github.com/aloctavodia) in [#256](https://github.com/arviz-devs/arviz-base/pull/256)

### Documentation

* Add `AGENTS.md` with bug guidance by [@jordandeklerk](https://github.com/jordandeklerk) in [#247](https://github.com/arviz-devs/arviz-base/pull/247)
* Add navigation link to main ArviZ-base documentation by [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) in [#251](https://github.com/arviz-devs/arviz-base/pull/251)
* Clarify that ArviZ is not participating in GSoC for 2027 by [@aloctavodia](https://github.com/aloctavodia) in [#252](https://github.com/arviz-devs/arviz-base/pull/252)
* Add templates by [@aloctavodia](https://github.com/aloctavodia) in [#255](https://github.com/arviz-devs/arviz-base/pull/255)
* Expand contribution guidelines by [@aloctavodia](https://github.com/aloctavodia) in [#258](https://github.com/arviz-devs/arviz-base/pull/258)


## New Contributors
* [@raashish1601](https://github.com/raashish1601) made their first contribution in [#231](https://github.com/arviz-devs/arviz-base/pull/231)
* [@anishmehta24](https://github.com/anishmehta24) made their first contribution in [#238](https://github.com/arviz-devs/arviz-base/pull/238)
* [@anonymousd3vil-ops](https://github.com/anonymousd3vil-ops) made their first contribution in [#251](https://github.com/arviz-devs/arviz-base/pull/251)
* [@Sh3720](https://github.com/Sh3720) made their first contribution in [#250](https://github.com/arviz-devs/arviz-base/pull/250)
* [@sohailshk](https://github.com/sohailshk) made their first contribution in [#248](https://github.com/arviz-devs/arviz-base/pull/248)
* [@Cherith1222](https://github.com/Cherith1222) made their first contribution in [#234](https://github.com/arviz-devs/arviz-base/pull/234)
* [@parth-patel010](https://github.com/parth-patel010) made their first contribution in [#237](https://github.com/arviz-devs/arviz-base/pull/237)
* [@AryanRG](https://github.com/AryanRG) made their first contribution in [#239](https://github.com/arviz-devs/arviz-base/pull/239)
* [@YashAnand69](https://github.com/YashAnand69) made their first contribution in [#232](https://github.com/arviz-devs/arviz-base/pull/232)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v1.3.1...v1.4.0

[Changes][v1.4.0]


<a id="v1.3.1"></a>
# [v1.3.1](https://github.com/arviz-devs/arviz-base/releases/tag/v1.3.1) - 2026-09-25

## What's Changed
* Add stats.bfmi_threshold rcParam entry by [@majiayu000](https://github.com/majiayu000) in [#126](https://github.com/arviz-devs/arviz-base/pull/126)
* Update citation information by [@aloctavodia](https://github.com/aloctavodia) in [#225](https://github.com/arviz-devs/arviz-base/pull/225)


## New Contributors
* [@majiayu000](https://github.com/majiayu000) made their first contribution in [#126](https://github.com/arviz-devs/arviz-base/pull/126)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v1.3.0...v1.3.1

[Changes][v1.3.1]


<a id="v1.3.0"></a>
# [v1.3.0](https://github.com/arviz-devs/arviz-base/releases/tag/v1.3.0) - 2026-08-11

## What's Changed

### Documentation
* Update Code of Conduct by [@OriolAbril](https://github.com/OriolAbril) in [#205](https://github.com/arviz-devs/arviz-base/pull/205)

### Maintenance and bug fixes
* Fix for numpyro lp sign by [@damonbayer](https://github.com/damonbayer) in [#207](https://github.com/arviz-devs/arviz-base/pull/207)
* Add posterior group to datatree_binary by [@aloctavodia](https://github.com/aloctavodia) in [#209](https://github.com/arviz-devs/arviz-base/pull/209)
* Replaces the version-named test envs with tox -e test by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#210](https://github.com/arviz-devs/arviz-base/pull/210)
* Update docstub to 0.6 and regenerate stubs by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#208](https://github.com/arviz-devs/arviz-base/pull/208)
* Fix post-release workflow by [@OriolAbril](https://github.com/OriolAbril) in [#203](https://github.com/arviz-devs/arviz-base/pull/203)
* PyData inspired fixes by [@OriolAbril](https://github.com/OriolAbril) in [#204](https://github.com/arviz-devs/arviz-base/pull/204)
* Close files after loading example data and update development pip install instructions by [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) in [#215](https://github.com/arviz-devs/arviz-base/pull/215)
* add pylint to arviz-base by [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) in [#214](https://github.com/arviz-devs/arviz-base/pull/214)

## New Contributors
* [@damonbayer](https://github.com/damonbayer) made their first contribution in [#207](https://github.com/arviz-devs/arviz-base/pull/207)
* [@PiyushPanwarFST](https://github.com/PiyushPanwarFST) made their first contribution in [#210](https://github.com/arviz-devs/arviz-base/pull/210)
* [@b25cs1051-KUSH](https://github.com/b25cs1051-KUSH) made their first contribution in [#215](https://github.com/arviz-devs/arviz-base/pull/215)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v1.2.0...v1.3.0

[Changes][v1.3.0]


<a id="v1.2.0"></a>
# [v1.2.0](https://github.com/arviz-devs/arviz-base/releases/tag/v1.2.0) - 2026-06-12

## What's Changed
* Update datatree notebook by [@symeneses](https://github.com/symeneses) in [#188](https://github.com/arviz-devs/arviz-base/pull/188)
* Add constant data to datatree_regression by [@aloctavodia](https://github.com/aloctavodia) in [#197](https://github.com/arviz-devs/arviz-base/pull/197)
* prepare relase and improve import times by [@OriolAbril](https://github.com/OriolAbril) in [#201](https://github.com/arviz-devs/arviz-base/pull/201)


**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v1.1.0...v1.2.0

[Changes][v1.2.0]


<a id="v1.1.0"></a>
# [v1.1.0](https://github.com/arviz-devs/arviz-base/releases/tag/v1.1.0) - 2026-04-23

## What's Changed

### New Features
* Handle objects with _array_ method in convert_to_datatree by [@Chirag3841](https://github.com/Chirag3841) in [#160](https://github.com/arviz-devs/arviz-base/pull/160)
* load_data provide better suggestions by [@aloctavodia](https://github.com/aloctavodia) in [#186](https://github.com/arviz-devs/arviz-base/pull/186)
* Numpyro Converter refactor by [@kylejcaron](https://github.com/kylejcaron) in [#142](https://github.com/arviz-devs/arviz-base/pull/142)

### Documentation
* Update readme by [@aloctavodia](https://github.com/aloctavodia) in [#167](https://github.com/arviz-devs/arviz-base/pull/167)
* Add CITATION.CFF by [@aloctavodia](https://github.com/aloctavodia) in [#168](https://github.com/arviz-devs/arviz-base/pull/168)
* Fix parameter name mismatch in extract and add missing parameter descriptions by [@mahidhiman12](https://github.com/mahidhiman12) in [#158](https://github.com/arviz-devs/arviz-base/pull/158)
* Add missing parameter descriptions in utils.py and fix typo by [@mahidhiman12](https://github.com/mahidhiman12) in [#161](https://github.com/arviz-devs/arviz-base/pull/161)
* Update reference for ArviZ by [@aloctavodia](https://github.com/aloctavodia) in [#162](https://github.com/arviz-devs/arviz-base/pull/162) and [@aloctavodia](https://github.com/aloctavodia) in [#169](https://github.com/arviz-devs/arviz-base/pull/169)

### Maintenance and bug fixes
* set kind=auto as default and add validation module by [@OriolAbril](https://github.com/OriolAbril) in [#152](https://github.com/arviz-devs/arviz-base/pull/152)
* remove unused isort and black from check extras by [@mahidhiman12](https://github.com/mahidhiman12) in [#181](https://github.com/arviz-devs/arviz-base/pull/181)
* add ignore for xarray related timedelta dtype deprecation by [@OriolAbril](https://github.com/OriolAbril) in [#184](https://github.com/arviz-devs/arviz-base/pull/184)
* Improve type hints in utils module by [@Shlokpalrecha](https://github.com/Shlokpalrecha) in [#170](https://github.com/arviz-devs/arviz-base/pull/170)


## New Contributors
* [@Chirag3841](https://github.com/Chirag3841) made their first contribution in [#160](https://github.com/arviz-devs/arviz-base/pull/160)
* [@mahidhiman12](https://github.com/mahidhiman12) made their first contribution in [#158](https://github.com/arviz-devs/arviz-base/pull/158)
* [@Shlokpalrecha](https://github.com/Shlokpalrecha) made their first contribution in [#170](https://github.com/arviz-devs/arviz-base/pull/170)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v1.0.0...v1.1.0

[Changes][v1.1.0]


<a id="v1.0.0"></a>
# [v1.0.0](https://github.com/arviz-devs/arviz-base/releases/tag/v1.0.0) - 2026-03-02

## What's Changed

### New Features
* Add envelope_prob entry to rcParams by [@NeerjaKasture](https://github.com/NeerjaKasture) in [#138](https://github.com/arviz-devs/arviz-base/pull/138)

### Documentation
* Update example data to use consistent urls for remote data by [@OriolAbril](https://github.com/OriolAbril) in [#137](https://github.com/arviz-devs/arviz-base/pull/137)
* Dev version update and better docstub hook default by [@OriolAbril](https://github.com/OriolAbril) in [#141](https://github.com/arviz-devs/arviz-base/pull/141)
* Contributing docs and workflow improvements by [@OriolAbril](https://github.com/OriolAbril) in [#144](https://github.com/arviz-devs/arviz-base/pull/144)
* Add CmdStanPy getting-started example by [@patelshivani2283-lab](https://github.com/patelshivani2283-lab) in [#143](https://github.com/arviz-devs/arviz-base/pull/143)


## New Contributors
* [@NeerjaKasture](https://github.com/NeerjaKasture) made their first contribution in [#138](https://github.com/arviz-devs/arviz-base/pull/138)
* [@patelshivani2283-lab](https://github.com/patelshivani2283-lab) made their first contribution in [#143](https://github.com/arviz-devs/arviz-base/pull/143)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.8.2...v1.0.0

[Changes][v1.0.0]


<a id="v0.8.2"></a>
# [v0.8.2](https://github.com/arviz-devs/arviz-base/releases/tag/v0.8.2) - 2026-01-16

## What's Changed

### Maintenance and bug fixes

* Install h5netcdf with h5py by [@tomicapretto](https://github.com/tomicapretto) in [#135](https://github.com/arviz-devs/arviz-base/pull/135)


**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.8.1...v0.8.2

[Changes][v0.8.2]


<a id="v0.8.1"></a>
# [v0.8.1](https://github.com/arviz-devs/arviz-base/releases/tag/v0.8.1) - 2026-01-15

## What's Changed

### Maintenance and bug fixes

* Update example data by [@OriolAbril](https://github.com/OriolAbril) in [#132](https://github.com/arviz-devs/arviz-base/pull/132)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.8.0...v0.8.1

[Changes][v0.8.1]


<a id="v0.8.0"></a>
# [v0.8.0](https://github.com/arviz-devs/arviz-base/releases/tag/v0.8.0) - 2026-01-15

## What's Changed

### New Features

* Add `"round_to"` entry to `rcParams` by [@aloctavodia](https://github.com/aloctavodia) in [#120](https://github.com/arviz-devs/arviz-base/pull/120)

### Maintenance and bug fixes

* Bump the actions group with 2 updates by [@dependabot](https://github.com/dependabot)[bot] in [#125](https://github.com/arviz-devs/arviz-base/pull/125)
* Use Zenodo as a backup source for datasets by [@aloctavodia](https://github.com/aloctavodia) in [#127](https://github.com/arviz-devs/arviz-base/pull/127)

### Documentation

* Update labels related imports and cross-references by [@OriolAbril](https://github.com/OriolAbril) in [#118](https://github.com/arviz-devs/arviz-base/pull/118)
* Correct typo by [@star1327p](https://github.com/star1327p) in [#119](https://github.com/arviz-devs/arviz-base/pull/119)
* Add roaches example by [@aloctavodia](https://github.com/aloctavodia) in [#121](https://github.com/arviz-devs/arviz-base/pull/121) and [#122](https://github.com/arviz-devs/arviz-base/pull/122)

## New Contributors

* [@tomicapretto](https://github.com/tomicapretto) made their first contribution in [#129](https://github.com/arviz-devs/arviz-base/pull/129)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.7.0...v0.8.0

[Changes][v0.8.0]


<a id="v0.7.0"></a>
# [v0.7.0](https://github.com/arviz-devs/arviz-base/releases/tag/v0.7.0) - 2025-11-11

## What's Changed

### New Features

* add some more flexibility to dataset_to conveters by [@OriolAbril](https://github.com/OriolAbril) in [#63](https://github.com/arviz-devs/arviz-base/pull/63)
* adds label_type parameter in dataset_to_dataarray function by [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) in [#81](https://github.com/arviz-devs/arviz-base/pull/81)
* Add `get_unconstrained_samples` function by [@symeneses](https://github.com/symeneses) in [#82](https://github.com/arviz-devs/arviz-base/pull/82)
* Add function to retrieve citations for arviz or methods implemented in arviz by [@aloctavodia](https://github.com/aloctavodia) in [#77](https://github.com/arviz-devs/arviz-base/pull/77) and in [#89](https://github.com/arviz-devs/arviz-base/pull/89)
* add flag to disable checking in variables are present by [@aloctavodia](https://github.com/aloctavodia) in [#93](https://github.com/arviz-devs/arviz-base/pull/93)
* Numpyro MCMC autodims migration by [@kylejcaron](https://github.com/kylejcaron) in [#88](https://github.com/arviz-devs/arviz-base/pull/88)
* Set default ci_prob to 0.89 by [@aloctavodia](https://github.com/aloctavodia) in [#99](https://github.com/arviz-devs/arviz-base/pull/99)
* Add censored cats example and test datatree for plot_pcc_censored by [@aloctavodia](https://github.com/aloctavodia) in [#100](https://github.com/arviz-devs/arviz-base/pull/100)
* Add PyStan converter by [@aloctavodia](https://github.com/aloctavodia) in [#47](https://github.com/arviz-devs/arviz-base/pull/47)


### Maintenance and bug fixes
* Revert docstub install and update version by [@aloctavodia](https://github.com/aloctavodia) in [#74](https://github.com/arviz-devs/arviz-base/pull/74)
* Type checking by [@symeneses](https://github.com/symeneses) in [#75](https://github.com/arviz-devs/arviz-base/pull/75)
* Fix CI error due to jax-numpyro incompatibility by [@OriolAbril](https://github.com/OriolAbril) in [#84](https://github.com/arviz-devs/arviz-base/pull/84)
* Bump actions/checkout from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#91](https://github.com/arviz-devs/arviz-base/pull/91)
* Bump actions/download-artifact from 4 to 5 by [@dependabot](https://github.com/dependabot)[bot] in [#92](https://github.com/arviz-devs/arviz-base/pull/92)
* Patch CI so it passes again by [@OriolAbril](https://github.com/OriolAbril) in [#94](https://github.com/arviz-devs/arviz-base/pull/94)
* Bump actions/setup-python from 5 to 6 by [@dependabot](https://github.com/dependabot)[bot] in [#96](https://github.com/arviz-devs/arviz-base/pull/96)
* Update docstub and improve some type hints by [@OriolAbril](https://github.com/OriolAbril) in [#86](https://github.com/arviz-devs/arviz-base/pull/86)
* Fix and update CI by [@OriolAbril](https://github.com/OriolAbril) in [#111](https://github.com/arviz-devs/arviz-base/pull/111)
* Added `from_numpyro_svi` converter by [@kylejcaron](https://github.com/kylejcaron) in [#95](https://github.com/arviz-devs/arviz-base/pull/95)
* Add dataset for testing R2 function and add reference pseudo-variance bernoulli by [@aloctavodia](https://github.com/aloctavodia) in [#115](https://github.com/arviz-devs/arviz-base/pull/115)


### Documentation
* Add new citations from `loo_score()` by [@jordandeklerk](https://github.com/jordandeklerk) in [#98](https://github.com/arviz-devs/arviz-base/pull/98)
* Add Kaplan Meir reference by [@aloctavodia](https://github.com/aloctavodia) in [#101](https://github.com/arviz-devs/arviz-base/pull/101)
* Correct two more typos in documentation by [@star1327p](https://github.com/star1327p) in [#102](https://github.com/arviz-devs/arviz-base/pull/102)
* Fix typo compabible -> compatible by [@star1327p](https://github.com/star1327p) in [#103](https://github.com/arviz-devs/arviz-base/pull/103)
* Add cross-ref link to the function `arviz_base.clear_data_home` by [@star1327p](https://github.com/star1327p) in [#104](https://github.com/arviz-devs/arviz-base/pull/104)
* Correct a few formatting issues in Working with Data Tree by [@star1327p](https://github.com/star1327p) in [#112](https://github.com/arviz-devs/arviz-base/pull/112)
* Fix typo "he order" -> "the order" by [@star1327p](https://github.com/star1327p) in [#114](https://github.com/arviz-devs/arviz-base/pull/114)


## New Contributors
* [@symeneses](https://github.com/symeneses) made their first contribution in [#75](https://github.com/arviz-devs/arviz-base/pull/75)
* [@The-Broken-Keyboard](https://github.com/The-Broken-Keyboard) made their first contribution in [#81](https://github.com/arviz-devs/arviz-base/pull/81)
* [@kylejcaron](https://github.com/kylejcaron) made their first contribution in [#88](https://github.com/arviz-devs/arviz-base/pull/88)
* [@jordandeklerk](https://github.com/jordandeklerk) made their first contribution in [#98](https://github.com/arviz-devs/arviz-base/pull/98)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.6.0...v0.7.0

[Changes][v0.7.0]


<a id="v0.6.0"></a>
# [v0.6.0](https://github.com/arviz-devs/arviz-base/releases/tag/v0.6.0) - 2025-06-16

## What's Changed

## New Features
* Add references_to_dataset function by [@OriolAbril](https://github.com/OriolAbril) in [#50](https://github.com/arviz-devs/arviz-base/pull/50)
* Explicitly load example datasets by [@OriolAbril](https://github.com/OriolAbril) in [#51](https://github.com/arviz-devs/arviz-base/pull/51)
* Add support for nd arrays in references_to_dataset by [@rohanbabbar04](https://github.com/rohanbabbar04) in [#53](https://github.com/arviz-devs/arviz-base/pull/53)
* Support stacked sample dims in dataset_to_dataarray by [@OriolAbril](https://github.com/OriolAbril) in [#60](https://github.com/arviz-devs/arviz-base/pull/60)

## Maintenance and bug fixes
* Improve publish workflow by [@OriolAbril](https://github.com/OriolAbril) in [#52](https://github.com/arviz-devs/arviz-base/pull/52)
* Type hints from docstrings by [@OriolAbril](https://github.com/OriolAbril) in [#54](https://github.com/arviz-devs/arviz-base/pull/54)
* Some updates to pre-commit and tox -e check by [@OriolAbril](https://github.com/OriolAbril) in [#58](https://github.com/arviz-devs/arviz-base/pull/58)
* Move some datasets from arviz-plots and arviz-stats by [@aloctavodia](https://github.com/aloctavodia) in [#65](https://github.com/arviz-devs/arviz-base/pull/65)
* add tests for automatic naming of dimensions by [@OriolAbril](https://github.com/OriolAbril) in [#29](https://github.com/arviz-devs/arviz-base/pull/29)
* Expose testing module by [@aloctavodia](https://github.com/aloctavodia) in [#68](https://github.com/arviz-devs/arviz-base/pull/68)
* clean rcparams by [@aloctavodia](https://github.com/aloctavodia) in [#69](https://github.com/arviz-devs/arviz-base/pull/69)


## Documentation
* Add new examples by [@aloctavodia](https://github.com/aloctavodia) in [#43](https://github.com/arviz-devs/arviz-base/pull/43)
* Correct a class label ref in  WorkingWithDataTree.ipynb by [@star1327p](https://github.com/star1327p) in [#45](https://github.com/arviz-devs/arviz-base/pull/45)
* Correct a typo for "data reorganization" by [@star1327p](https://github.com/star1327p) in [#48](https://github.com/arviz-devs/arviz-base/pull/48)
* Fix link for ArviZ in Context by [@star1327p](https://github.com/star1327p) in [#49](https://github.com/arviz-devs/arviz-base/pull/49)
* Correct a few typos in WorkingWithDataTree.ipynb by [@star1327p](https://github.com/star1327p) in [#57](https://github.com/arviz-devs/arviz-base/pull/57)
* Improve docstring for convert_to_dataset by [@Quantum-Kayak](https://github.com/Quantum-Kayak) in [#56](https://github.com/arviz-devs/arviz-base/pull/56)
* Correct a method label ref in Conversion Guide Emcee by [@star1327p](https://github.com/star1327p) in [#62](https://github.com/arviz-devs/arviz-base/pull/62)

## New Contributors
* [@star1327p](https://github.com/star1327p) made their first contribution in [#45](https://github.com/arviz-devs/arviz-base/pull/45)
* [@rohanbabbar04](https://github.com/rohanbabbar04) made their first contribution in [#53](https://github.com/arviz-devs/arviz-base/pull/53)
* [@Quantum-Kayak](https://github.com/Quantum-Kayak) made their first contribution in [#56](https://github.com/arviz-devs/arviz-base/pull/56)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.5.0...v0.6.0

[Changes][v0.6.0]


<a id="v0.5.0"></a>
# [v0.5.0](https://github.com/arviz-devs/arviz-base/releases/tag/v0.5.0) - 2025-03-20

## What's Changed
* Change default ci_prob to 0.94 by [@aloctavodia](https://github.com/aloctavodia) in [#37](https://github.com/arviz-devs/arviz-base/pull/37)
* Add SBC datatree example by [@aloctavodia](https://github.com/aloctavodia) in [#38](https://github.com/arviz-devs/arviz-base/pull/38)
* Add `from_numpyro` converter by [@aloctavodia](https://github.com/aloctavodia) in [#39](https://github.com/arviz-devs/arviz-base/pull/39)


## New Contributors
* [@github-actions](https://github.com/github-actions) made their first contribution in [#35](https://github.com/arviz-devs/arviz-base/pull/35)

**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.4.0...v0.5.0

[Changes][v0.5.0]


<a id="v0.4.0"></a>
# [v0.4.0](https://github.com/arviz-devs/arviz-base/releases/tag/v0.4.0) - 2025-03-05

## What's Changed
* post release tasks and update ci versions by [@OriolAbril](https://github.com/OriolAbril) in [#27](https://github.com/arviz-devs/arviz-base/pull/27)
* use DataTree from xarray instead of from xarray-datatree by [@OriolAbril](https://github.com/OriolAbril) in [#24](https://github.com/arviz-devs/arviz-base/pull/24)
* add dataset->stacked dataarray/dataframe converters by [@OriolAbril](https://github.com/OriolAbril) in [#25](https://github.com/arviz-devs/arviz-base/pull/25)
* keepdataset by [@aloctavodia](https://github.com/aloctavodia) in [#30](https://github.com/arviz-devs/arviz-base/pull/30)
* Add crabs datasets by [@aloctavodia](https://github.com/aloctavodia) in [#31](https://github.com/arviz-devs/arviz-base/pull/31)
* Automatic changelog by [@aloctavodia](https://github.com/aloctavodia) in [#32](https://github.com/arviz-devs/arviz-base/pull/32)



**Full Changelog**: https://github.com/arviz-devs/arviz-base/compare/v0.3.0...v0.4.0

[Changes][v0.4.0]


[v1.4.0]: https://github.com/arviz-devs/arviz-base/compare/v1.3.1...v1.4.0
[v1.3.1]: https://github.com/arviz-devs/arviz-base/compare/v1.3.0...v1.3.1
[v1.3.0]: https://github.com/arviz-devs/arviz-base/compare/v1.2.0...v1.3.0
[v1.2.0]: https://github.com/arviz-devs/arviz-base/compare/v1.1.0...v1.2.0
[v1.1.0]: https://github.com/arviz-devs/arviz-base/compare/v1.0.0...v1.1.0
[v1.0.0]: https://github.com/arviz-devs/arviz-base/compare/v0.8.2...v1.0.0
[v0.8.2]: https://github.com/arviz-devs/arviz-base/compare/v0.8.1...v0.8.2
[v0.8.1]: https://github.com/arviz-devs/arviz-base/compare/v0.8.0...v0.8.1
[v0.8.0]: https://github.com/arviz-devs/arviz-base/compare/v0.7.0...v0.8.0
[v0.7.0]: https://github.com/arviz-devs/arviz-base/compare/v0.6.0...v0.7.0
[v0.6.0]: https://github.com/arviz-devs/arviz-base/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/arviz-devs/arviz-base/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/arviz-devs/arviz-base/tree/v0.4.0

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->
