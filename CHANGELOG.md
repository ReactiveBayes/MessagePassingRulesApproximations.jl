# Changelog

All notable changes to MessagePassingRulesApproximations.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12-07

### Changed

- The code now lives in [ExpectationApproximations](https://github.com/ReactiveBayes/ExpectationApproximations.jl)
  1.0 and later, as its module `MPRACompat`, and this package re-exports it. The names that 1.0
  exports, and `sigma_point_parameters`, are the same bindings, so
  `MessagePassingRulesApproximations.Unscented === ExpectationApproximations.MPRACompat.Unscented`,
  and methods that other packages add to these functions keep working. Signatures and results are
  those of 1.0, which the tests of ExpectationApproximations check against 1.0 itself, with two
  exceptions:
  - the Gauss–Hermite weights come from the Golub–Welsch rule of ExpectationApproximations, which is
    more accurate; weights and results agree with 1.0's to within `1e-8` relative;
  - a covariance that is not positive definite throws a `PosDefException` from `cholesky`, where
    1.0 factorised a nearby positive definite matrix and returned numbers.
- Dependencies: ExpectationApproximations replaces FastCholesky, FastGaussQuadrature, ForwardDiff
  and LinearAlgebra. Through it the package depends on BayesBase and Distributions; it still
  depends on no rule system and not on ExponentialFamily, and the test of its dependency closure
  checks only that now.
- Outside a module that uses this package, the types print with their new home, such as
  `ExpectationApproximations.MPRACompat.Unscented`.
- The documentation includes the docstrings of `ExpectationApproximations.MPRACompat` and points
  to the migration guide of ExpectationApproximations, for code that moves to its backends.

## [1.0.0] - 2026-10-06

The first release: the numerics the node packages of the ReactiveMP ecosystem share (the unscented transform, local
linearisation, Gauss–Hermite cubature and a Rauch–Tung–Striebel smoother), developed in the
[ReactiveMP](https://github.com/ReactiveBayes/ReactiveMP.jl) repository, whose history this
repository keeps.

[Unreleased]: https://github.com/ReactiveBayes/MessagePassingRulesApproximations.jl/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/ReactiveBayes/MessagePassingRulesApproximations.jl/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/ReactiveBayes/MessagePassingRulesApproximations.jl/releases/tag/v1.0.0
