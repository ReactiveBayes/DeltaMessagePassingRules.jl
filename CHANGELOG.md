# Changelog

All notable changes to DeltaMessagePassingRules.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.6.1]

### Changed

- Replaces `Matrix{T}(Symmetric(κp .* (μ * μ' .+ Σ)))` (and the `PointMass` `κp .* (μ * μ')`
  branch) in `DetLinear`'s backward `:in` and `:w` rules with a single upper-triangular `@simd` loop
  (`_detlinear_prec_matrix`), cutting allocations from 3–4 `d×d` matrices to 1 while computing half
  the entries with exact symmetry.

## [1.6.0]

### Added

- `DeltaMessagePassingRulesClosedFormExpectationsExt` now maps `PulledBack` and
  `PushforwardMessage` on `PiecewiseLinear` activations (including `LeakyReLU` and monotone PWL
  splines) with univariate Gaussian messages (proper or improper) to `PiecewiseQuadraticKernel`,
  computing exact natural-gradient targets in closed form without quadrature, with direct
  `monotone_pushforward` and `log_density` fast paths.

### Changed

- The `ClosedFormExpectations` extension requires ClosedFormExpectations 1.3, which introduces
  `PiecewiseLinear`, `LeakyReLU`, and `PiecewiseQuadraticKernel`.
- `closed_form_target` for univariate Gaussian beliefs now returns a static `SVector`.

## [1.5.0]

### Added

- `NaturalGradientForm(; belief_propagation = :default | :all)`: opt-in belief-propagation
  (`TiltedJointMessage`) messages over non-Gaussian continuous messages (such as `Gamma`, `Beta`,
  and proper `ExponentialFamilyDistribution`s) when `belief_propagation = :all`, including Laplace
  integration in unconstrained positive coordinates for improper `Gamma` cavities and `same_density`
  support for `Gamma` and `ExponentialFamilyDistribution` messages. The default `:default` preserves
  existing behaviour (#14).

### Changed

- `PushforwardMessage(exp, (Normal,))` now evaluates its exact log-density directly for both proper
  (`LogNormal`) and improper (`(ξ - 1) log λ - (w / 2) (log λ)²`) univariate Gaussian inputs (#15).
- `DeltaMessagePassingRulesClosedFormExpectationsExt` now maps `PushforwardMessage(exp, (Normal,))`
  to `LogNormalKernel` and `PushforwardMessage(log, (Gamma,))` to `LogGammaKernel`, so
  natural-gradient targets for `exp`/`log` pushforward messages evaluate in closed form via
  `ClosedFormExpectations` instead of numerical quadrature (#15).
- The `ClosedFormExpectations` extension requires ClosedFormExpectations 1.1, the first with
  `LogNormalKernel` (#15).

### Fixed

- `is_proper_message` checks every Gaussian message, not only the weighted-mean form: a normal in
  mean–variance or mean–precision form with a negative or non-finite variance or precision is
  improper, and a tilted joint message integrates it through its kernel, as it does a weighted-mean
  one, instead of through its `logpdf`, which is undefined there (#14).

## [1.4.0]

### Added

- `DetLinear` now accepts a constant `PointMass` bias `b` (such as `b = 0.0` when folding the
  bias into the weight vector `w`) in its forward (`:out`), backward (`:in`, `:w`), and joint
  marginal (`(:w, :b, :in)`) rules.

### Changed

- The log-density of a `TiltedJointMessage`, `log ∫ f ∏ cⱼ` over the other free inputs, prepares
  the points of its backend once, not at every `x`, and sums them with an online `logsumexp` over
  a factor whose arguments are typed by slot. It is 14 to 100 times faster and allocates little or
  nothing, and natural-gradient sites over it are up to 250 times faster; its values and
  derivatives are those of 1.3 to rounding. A stochastic backend, such as `MonteCarlo`, still
  draws afresh at each `x`, so that its error averages out over the points of a target (#11, #13).
- The natural-gradient target at a Gamma belief is computed in one pass in static vectors, without
  allocating, and by default with ExpectationApproximations' `DoubleExponential`, which adds points
  where the log-density is sharp, instead of `UnconstrainedLegendre`. Targets, and so posteriors,
  at Gamma beliefs move: smooth log-densities by about `1e-12` and steep ones by up to the error of
  `UnconstrainedLegendre` (a median of `2e-5` for steep sigmoids, where `DoubleExponential` is about
  `1e-8` off). A Gamma target with an explicit `backend` uses its direct expectation too, so that
  `DoubleExponential` and `EADefault` add points there. ExpectationApproximations 1.2 is required
  (#11, #13).
- The log-normaliser of a `TiltedJointMessage` is `-Inf` where the factor is `-Inf` at every point,
  and `Inf` where it is `Inf` at one point, where it was `NaN`. A log-normaliser that is not finite
  has `NaN` derivatives (#11).

## [1.3.1]

### Fixed

- Under cavity propagation, the message towards an input of a stochastic node whose other edges
  carry discrete messages, such as `y ~ Sigmoid(logit)` with a `Bernoulli` message on `y`, is
  belief propagation's message, summed exactly over their support, instead of the expected
  log-density, which treated `Bernoulli(0.5)` like an observation `y = 0.5`.
- The message of a finite discrete distribution node towards `:out` is a `DiscreteNonParametric`
  computed on its support.
- The message towards an input of a deterministic node is the expected log-density, not belief
  propagation's, when another input comes as a mean-field marginal.
- A `GammaShapeRate` with a non-positive shape or rate, and an improper
  `ExponentialFamilyDistribution`, count as improper messages.

## [1.3.0]

### Changed

- `family_parameters` gives the natural parameters of a univariate Gaussian or a Gamma as a static
  vector of two numbers (an `SVector`) instead of a `Vector`, so that a natural-gradient step at
  such a cavity runs through the same code without allocating parameter vectors. StaticArrays,
  already a dependency of BayesBase and ExponentialFamily, is a new direct dependency.

### Fixed

- A natural-gradient site at a univariate Gaussian cavity is about ten times faster: its Stein
  estimate is one pass over the quadrature points, with Gauss-Hermite points computed as needed,
  and the step is compiled for the Gaussian family. The sites are the same.
- A `PushforwardMessage` of one random input is made about thirty times faster: the monotonicity
  check allocates nothing and stops at the first derivative of the wrong sign, and a function of
  several inputs, of which all but one are point masses, is no longer wrapped for that case.
- The expectation fallback answers the messages of a `DeltaFn` node towards `:out` and, for a node
  of one input, towards `:in` without sorting its inputs into a dictionary, and a node that is a
  function, such as `-`, still reaches the fallback.
- Together, a training run of the Bayesian neural network example takes about 1.6 s instead of
  3.8 s, with the same posteriors.
- Reuse default expectation rules instead of rebuilding their quadrature on each projection,
  including when a caller supplies its own backend. Expensive fallback starts and domain queries
  are evaluated only when needed.
- Reuse a `PushforwardMessage`'s monotonicity analysis for domain queries, including an unknown
  domain, while preserving deferred preparation errors.
- Project `exp` of a univariate Gaussian directly onto its exact Gaussian in log coordinates
  under `VariationalForm`, without numerical optimization.
- Return a Gaussian message's natural-gradient site directly when its cavity is in the same
  Gaussian family, without allocating packed natural parameters or computing cavity moments.

## [1.2.1]

### Fixed

- A `PushforwardMessage` prepares its log-density once, when it is made, instead of on every
  evaluation, and inverts a function that InverseFunctions knows an inverse of, such as `exp` or
  `logistic`, directly instead of by bisection. Each evaluation repeated the test for monotonicity
  and the bisection, so the projections of a variable such as `λ := exp(z)` evaluated thousands of
  times per message were slow: on a Poisson regression with 5190 observations, an iteration of
  `NaturalGradientPropagation()` is about nine times faster, with the same result. InverseFunctions
  is a new dependency.

## [1.2.0]

### Added

- `DetLinear` (exported), a deterministic bilinear affine node `out = dot(w, in) + b` with no
  additive transition noise, running under `DefaultAlgorithm` with interfaces `out`, `w`, `b` and
  `in` (where `w` is a multivariate Gaussian, `b` and `out` are univariate Gaussians, and `in` is a
  multivariate Gaussian or an observed `PointMass` vector):
  - Forward message rule towards `:out`: exact moment-matched Gaussian of `wᵀ in + b` given `q(w)`,
    `q(b)` and `m(in)`, with variance `μ_wᵀ Σ_h μ_w + μ_hᵀ Σ_w μ_h + tr(Σ_w Σ_h) + v_b` (simplifying
    to `xᵀ Σ_w x + v_b` when `m(in)` is a `PointMass`).
  - Backward message rules towards `:in`, `:w` and `:b`: closed-form quadratic pullback of the
    Gaussian site `m(out)` in expectation over the other inputs' marginals, returning flat
    zero-precision messages when `m(out)` is flat and clamping negative precisions on `m(out)` to
    zero to keep precision matrices positive semidefinite.
  - Marginal update rule for `(:w, :b, :in)`: returns a `FactorizedCluster` of the fixed-point
    mean-field marginals `q(w)q(b)q(in)` (preserving `PointMass` on `in` when observed), matching
    the backward rules' factorization for the Bethe free energy without forming a joint matrix.
  - New documentation page "The DetLinear node" describing the node, its rules and limitations.

## [1.1.1]

### Fixed

- Under `NaturalGradientForm`, a closed message whose cavity is in no family with sites, such as a
  projection onto the domain while another edge's site has not formed, enters in its site form, as
  it does against a cavity of its family: a Beta as an `ExponentialFamilyDistribution`, a Gamma as a
  `GammaShapeRate`. A Beta that passed as it was did not multiply with the other edges' Beta sites,
  so a variable such as `y := tanh(x)` observed through Bernoulli nodes kept a projected marginal
  on the unit interval instead of a Beta.

## [1.1.0]

### Added

The parts of universal inference, for nodes without rules and beliefs without a closed form.
RxInfer's fallback schemes (`LocalLaplace()`, `LaplacePropagation()`, `ExpectationPropagation()`,
`NaturalGradientPropagation()`) combine them. All are public and not exported, and the new
documentation page "Universal inference" describes them.

- `ExpectationRuleFallback`, a rule fallback that computes the messages, joint marginals and
  average energies of a node from its log-density, using the expectation backend of the rule
  context:
  - From a stochastic node, the message is the expected log-density `x ↦ E_q[log f(x, ·)]` over
    all other inputs. A categorical is summed exactly, and the variance of a Gaussian is kept.
    When all other inputs are point masses, the message is exact, and its log scale is known up to
    the normaliser, which a projection computes. Towards `out` of a node that is a distribution,
    the message has the support of that distribution.
  - From a deterministic node, such as a `DeltaFn` without an approximation method, the message
    towards `out` is the moment-matched pushforward of the input messages: a Gaussian, or a point
    mass when the inputs are point masses. Towards an input, it is the message on `out` pulled
    back through the function, in expectation over the other inputs, and exact for a single
    input. A message on `out` in weighted-mean form, which may be improper, is pulled back as its
    kernel `ξᵀz - zᵀWz/2`.
  - The joint marginal of a cluster is the joint Laplace approximation of the node's log-density
    times the messages of its members, in the product of their domains, with ExponentialFamily's
    Gaussian on the real line. Known members, data or constants, are separate blocks in a
    `FactorizedCluster`. A single remaining member is its own marginal, in closed form where the
    node has the rule. The one vector input of a Delta node, with any constant inputs as blocks
    of their own, as `θ` in `dot(x, θ)`, is its own joint, also by Laplace's method. The fallback reports how the joint was computed with
    `with_outcome(joint, (method = :joint_laplace, converged, iterations))`, for the engine's
    events and an inference report.
  - The average energy is `-E_q[log f]` under the marginals of the clusters, including joints and
    groups, so the Bethe free energy is available under both belief propagation and mean field.
  - Towards an input of a stochastic node whose other edges carry an unprojected raw message, such
    as a product of likelihoods with no mode left by `nomode = :leave`, the message is belief
    propagation's `TiltedJointMessage`, the integral taken by Laplace's method, since no point set
    exists for an expectation over such a message.
- `LaplaceForm` and its projection `laplace_form(form, density, previous = nothing)`. A closed form
  is returned as it is, and a finite discrete product is normalised exactly. Any other product is
  replaced by Laplace's approximation in the unconstrained coordinates of its domain, computed by
  ExpectationApproximations, with ExponentialFamily's `NormalMeanVariance` or
  `MvNormalMeanCovariance` on the real line. The projection returns the log of the product's
  normaliser and the way it projected, `method`: `:closed_form`, `:point_mass`, `:discrete`,
  `:laplace`, or `:unprojected`. The last is used when `nomode = :leave` and no mode is found for
  a product, or the product does not tell its dimension, so that an exact rule downstream does
  not receive a Gaussian that carries almost no information. Given a previous mode, the
  projection starts there. A linearised product of many messages of one type is one factor, so
  the projection of a variable is compiled once for any number of messages.
- `VariationalForm` and `variational_form`, the variational counterpart of `LaplaceForm`. It
  projects a belief onto the Gaussian that minimises `KL(q ‖ p)`, in the same coordinates, with
  ExpectationApproximations' `gaussian_variational`, and returns the evidence lower bound as the
  log of the normaliser. This Gaussian is the fixed point of conjugate-computation variational
  inference and the optimal Gaussian under mean field. Natural-gradient propagation uses it to
  project the beliefs that have no sites.
- `MomentForm(; tol, maxiters, nomode, points, backend)` and `moment_form`, the counterpart for
  expectation propagation. It projects onto the Gaussian with the moments of the product, with
  ExpectationApproximations' `moment_matching`, which places its points on the Laplace
  approximation of the product. The quadrature is `GaussHermite(points)`, built once, or any
  `backend` that gives a point set for a Gaussian, such as `SphericalRadialCubature()` with 2d
  points in d dimensions.
- Cavity propagation, where a variable keeps one site per edge:
  - `site(form, message, cavity, previous = nothing)` computes the site
    `proj(message · cavity) / cavity` with a `LaplaceForm` (Laplace propagation) or a `MomentForm`
    (expectation propagation). A closed message is its own site, and if the cavity is not a
    Gaussian, the message passes. The cavity enters through its natural parameters, so an
    improper cavity, singular or indefinite, is handled, and the site is an
    `(Mv)NormalWeightedMeanPrecision` that may be improper. Properness is not checked. A raw
    message whose cavity has not formed passes as it is, with the outcome `:waiting`, and a
    cavity that is an unprojected product of raw messages is replaced by its Laplace
    approximation where that is a Gaussian. A projection that stops somewhere other than a
    maximum of the tilted density, as for one with no mode, gives no site (`nothing`, the edge
    keeps its last one), and one that runs out of iterations at a maximum gives its site with
    `converged = false`.
  - `ExpectationRuleFallback(propagation)` is the fallback under a propagation scheme. Its
    free-energy term is that of expectation propagation, `cavity_energy`,
    `-log ∫ f ∏ c + Σ E_q[log c]`, which needs the node's inbound messages as well as the
    marginals. The integral is taken in the unconstrained coordinates of each variable, read from
    its marginal, with the Jacobian, so a positive or bounded variable is never evaluated outside
    its support. The other terms of the free energy stay Bethe's. The sum is not a bound.
  - `PushforwardMessage(f, inputs)` is its unprojected message towards `out` of a deterministic
    node, the pushforward. Its site is the projection of the inputs' tilted density against the
    cavity of the output. Through a monotone function of one input, its domain is the image of the
    input's support, such as the positive numbers through `exp`.
  - `TiltedJointMessage` is its message towards one input of a node with several random inputs:
    the belief-propagation message, the factor integrated against the messages on the other
    edges. Its site is the target's block of the joint projection. If another input's message is
    not a Gaussian, or comes as a mean-field marginal, the message is the expected log-density.
  - `same_message` and `same_density` compare raw messages and Gaussians up to a tolerance, so
    that a site does not need to be projected again.
- Natural-gradient propagation (Lukashchuk et al., *Information Geometry of Message Passing*):
  - `NaturalGradientForm(; alpha = 0.5, beta = 0.2, max_step = Inf, tol = 1e-8, backend = nothing)`
    is a third site form. `site(::NaturalGradientForm, message, cavity, previous)` takes a damped
    heavy-ball step from the previous site of the edge, `previous.η` and `previous.velocity`,
    towards the natural-gradient target of the message, halved until the marginal is proper. The
    outcome is `(; method = :natural_gradient, converged, iterations, η, velocity)`, or
    `method = :nonfinite` where the target is not finite and the site stays. Where no halving
    keeps the marginal proper, the outcome holds the parameters of the site the edge keeps.
  - Its sites are in the family of the cavity, which can be any exponential family: a Gaussian of
    any dimension in weighted-mean form, a Gamma as `GammaShapeRate`, and another continuous
    univariate family, such as a Beta, as an `ExponentialFamilyDistribution`. A closed message of
    the family is its own site, and if the cavity is in no family, the message passes.
  - `natural_gradient_target(message, q, backend)` computes `G(q)⁻¹ Cov_q[T, ℓ]` in
    ExponentialFamily's natural parameters of the family of `q`. For a Gaussian it uses Stein's
    lemma, with the values of the log-density only. For other families it uses the definition,
    with ExponentialFamily's sufficient statistics and Fisher information. By default a
    univariate belief, a Gaussian included, uses ExpectationApproximations'
    `UnconstrainedLegendre`, Gauss–Legendre panels in the unconstrained coordinate of the domain,
    accurate for Gamma shapes and Beta parameters from 0.05, those below 1 included, and for a
    logistic likelihood under a broad Gaussian belief; a multivariate Gaussian uses 16
    Gauss–Hermite points per dimension. Packages can add closed forms with methods for their message
    types.
  - With ClosedFormExpectations 1.0 loaded (a package extension), the target has a closed form
    wherever ClosedFormExpectations has one for the gradient `BayesBase.expectation_gradient`, at a
    univariate Gaussian or Gamma belief, for a message whose log-density is an integrand it
    knows. Examples are a log-normal or a Laplace message, `Base.Fix1(logpdf, p)`, and a Gamma
    message pulled back through `exp`, ClosedFormExpectations' `LogGammaKernel`.
    `closed_form_integrand(message)` returns the integrand for a message type, and
    `closed_form_target(ℓ, q)` returns the closed form, or `nothing` if there is none.
  - `PushforwardMessage` has a log-density: the exact density of the pushforward for a monotone
    function of a single input, and the density of its moment-matched Gaussian otherwise. It
    takes the backend of that moment matching as a third field.
  - `laplace_form`, `variational_form` and `moment_form` return a proper
    `ExponentialFamilyDistribution`, such as a `Beta`, unchanged, as a closed form.
- `ExpectationRuleFallback(propagation; energy)` selects the free-energy term of a node without
  rules: `:cavity`, the term of expectation propagation and the default under a `LaplaceForm` or
  a `MomentForm`, or `:average`, the average energy and the default under a
  `NaturalGradientForm` and without sites. A `NaturalGradientForm` with `energy = :cavity` is an
  `ArgumentError`.
- `is_closed_form`, `GaussianMessage`, `family_parameters`, `family_site` and
  `weighted_mean_precision` are public, for packages that add messages and site policies.
- The hint for a Delta node without an approximation method names RxInfer's
  `fallback = LocalLaplace()`, which approximates all nodes without rules.

### Changed

- ExpectationApproximations, DomainSets, Compat, ForwardDiff and LinearAlgebra are dependencies;
  BayesBase 1.7 and MessagePassingRulesBase 1.2 are required.
- The errors and hints for a Delta node without a method no longer suggest `CVIProjection()`.
  For messages that are not Gaussian, they name RxInfer's `fallback = NaturalGradientPropagation()`.

### Deprecated

- `CVIProjection`: its constructors warn. They are the ones it had, with and without its type
  parameters, positional and by keyword. It is replaced by natural-gradient propagation,
  RxInfer's `infer(...; fallback = NaturalGradientPropagation())`, which needs no method on the
  Delta node and does not sample. `CVIProjection` will be removed in the next breaking release.

## [1.0.0] - 2026-10-12

The first release: the Delta node, a deterministic function of its inputs, under linearisation, the unscented transform or CVI projection, developed in the
[ReactiveMP](https://github.com/ReactiveBayes/ReactiveMP.jl) repository, whose history this
repository keeps.

[Unreleased]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.5.0...HEAD
[1.5.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/ReactiveBayes/DeltaMessagePassingRules.jl/releases/tag/v1.0.0
