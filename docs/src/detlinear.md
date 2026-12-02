# [The DetLinear node](@id det-linear)

```@meta
DocTestSetup = :(using DeltaMessagePassingRules, MessagePassingRulesBase, MessagePassingRulesApproximations, ExponentialFamily, BayesBase)
```

## Overview

[`DetLinear`](@ref) is a deterministic bilinear affine node, `out = dot(w, in) + b`, with no
additive transition noise. It is designed for linear layers in Bayesian neural networks and
bilinear latent-factor models where both the weight vector `w` and the input vector `in` are
multivariate Gaussians (or where `in` is an observed `PointMass` vector).

Standard `dot(w, in)` has no closed-form belief propagation rules when both inputs are Gaussian,
while `SoftDot` introduces an artificial Gaussian observation precision `γ` that ignores forward
weight uncertainty and can cause `γ tr(Σ_w Σ_in)` variance shrinkage in multi-layer models.
`DetLinear` avoids artificial transition noise by combining an exact moment-matched forward rule
with closed-form quadratic pullbacks towards `in`, `w` and `b`.

## Definition

The node is a [deterministic node](@extref MessagePassingRulesBase glossary-deterministic-node)
with Dirac delta density:

```math
p(\mathrm{out} \mid w, b, \mathrm{in}) = \delta\big(\mathrm{out} - (w^\top \mathrm{in} + b)\big).
```

### Forward message (`:out`)

Given marginals `q(w) = N(μ_w, Σ_w)`, `q(b) = N(μ_b, v_b)` and inbound message
`m(in) = N(μ_h, Σ_h)`, the message towards `out` matches the exact first and second moments of
`wᵀ in + b`:

```math
\overrightarrow{\mu}(\mathrm{out}) = \mathcal{N}\!\left(\mu_w^\top \mu_h + \mu_b,\;\;
\mu_w^\top \Sigma_h \mu_w + \mu_h^\top \Sigma_w \mu_h + \operatorname{tr}(\Sigma_w \Sigma_h) + v_b\right).
```

When `m(in)` is a `PointMass` at `x`, the terms with `Σ_h` vanish and the variance simplifies to
`xᵀ Σ_w x + v_b`.

### Backward messages (`:in`, `:w`, `:b`)

Given an outbound Gaussian site `m(out)` with weighted mean `ξ` and precision `κ` (clamped to
`κ₊ = max(κ, 0)`), each backward message is the exact quadratic pullback of
`ℓ(w, b, h) = ξ (wᵀ h + b) - ½ κ₊ (wᵀ h + b)²` in expectation over the other inputs' marginals:

```math
\begin{aligned}
\overleftarrow{\mu}(\mathrm{in}) &= \mathcal{N}_c\!\Big((\xi - \kappa_+ \mu_b)\,\mu_w,\;\; \kappa_+ (\mu_w \mu_w^\top + \Sigma_w)\Big), \\
\overleftarrow{\mu}(w) &= \mathcal{N}_c\!\Big((\xi - \kappa_+ \mu_b)\,\mu_h,\;\; \kappa_+ (\mu_h \mu_h^\top + \Sigma_h)\Big), \\
\overleftarrow{\mu}(b) &= \mathcal{N}_c\!\Big(\xi - \kappa_+ \mu_w^\top \mu_h,\;\; \kappa_+\Big).
\end{aligned}
```

When `m(out)` is flat (`ξ = 0, κ = 0`), every backward rule returns a flat zero-precision message.

### Factorized input marginal (`q(w)q(b)q(in)`) and Bethe free energy

Because `DetLinear` is deterministic, its term in the Bethe free energy is `-H[q(w, b, in)]`.
To stay consistent with the mean-field backward rules `q(w)q(b)q(in)`, the marginal rule for
`(:w, :b, :in)` returns a `FactorizedCluster((:w,) => q_w, (:b,) => q_b, (:in,) => q_in)` whose
factors are the fixed-point mean-field marginals under the inbound messages `(m_out, m_w, m_b, m_in)`.
At convergence these match the variable marginals exactly, so `-H[q(w, b, in)] = -(H[q(w)] + H[q(b)] + H[q(in)])`
cancels the input variable entropies cleanly with no $(2d + 1) \times (2d + 1)$ joint matrix.
When `in` is a `PointMass`, the rule returns `FactorizedCluster((:w,) => q_w, (:b,) => q_b, (:in,) => m_in)`.

## Interfaces

```@example detlinear
using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase
MessagePassingRulesBase.nodespec(DetLinear)
```

| name | meaning | messages and marginals the rules take |
|---|---|---|
| `out` | scalar affine output `wᵀ in + b` | `m[:out]` (`UnivariateNormalDistributionsFamily`) |
| `w` | weight vector | `q[:w]` and `m[:w]` (`MultivariateNormalDistributionsFamily`) |
| `b` | scalar bias | `q[:b]` and `m[:b]` (`UnivariateNormalDistributionsFamily`) |
| `in` | input vector | `m[:in]` and `q[:in]` (`MultivariateNormalDistributionsFamily` or `PointMass`) |

## Dependencies and supported rules

`DetLinear` runs under [`DefaultAlgorithm`](@extref MessagePassingRulesBase.DefaultAlgorithm), so
a model names no algorithm. Its declared dependencies are:

```@example detlinear
MessagePassingRulesBase.dependencies_spec(DetLinear, DefaultAlgorithm())
```

```@example detlinear
MessagePassingRulesBase.rule_coverage(DetLinear)
```

## Example

Computing the forward message towards `out` and the backward messages towards `w` and `in`:

```jldoctest detlinear
julia> q_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.0; 0.0 0.5]);

julia> q_b = NormalMeanVariance(0.5, 0.1);

julia> m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 0.0; 0.0 0.4]);

julia> fwd = getresult(@call_message_update_rule(
           node = DetLinear, target = :out,
           q = (w = q_w, b = q_b), m = (in = m_in,),
       ));

julia> all(mean_var(fwd) .≈ (0.5, 3.65))
true

julia> m_out = NormalWeightedMeanPrecision(1.2, 0.4);

julia> bwd_in = getresult(@call_message_update_rule(
           node = DetLinear, target = :in,
           m = (out = m_out,), q = (w = q_w, b = q_b),
       ));

julia> ξ_in, W_in = weightedmean_precision(bwd_in);

julia> ξ_in ≈ [1.0, -2.0] && W_in ≈ [0.5 -0.8; -0.8 1.8]
true
```

With an observed input `in = PointMass(x)` (such as the first layer of a neural network), the
same rules apply directly without wrapping `x` in a narrow Gaussian:

```jldoctest detlinear
julia> fwd_obs = getresult(@call_message_update_rule(
           node = DetLinear, target = :out,
           q = (w = q_w, b = q_b), m = (in = PointMass([2.0, 1.0]),),
       ));

julia> all(mean_var(fwd_obs) .≈ (0.5, 1.6))
true
```

## Limitations

- The forward rule reads `q(w)`, `q(b)` and `m(in)`, while the backward rules read `q(w)`, `q(b)`
  and `q(in)`, so models must initialise `q(w)`, `q(b)` and (when latent) `q(in)`.
- The combination of moment-matched forward and mean-field quadratic pullback is an approximate
  hybrid scheme; the `FactorizedCluster` marginal rule keeps the input entropy term
  `-H[q(w)] - H[q(b)] - H[q(in)]` consistent with the backward rules, while the forward Gaussian
  approximation on `out` makes the Bethe free energy an approximate diagnostic rather than a
  strict variational bound.
- Precisions on `m(out)` below zero are clamped to zero in the backward and joint rules to keep
  returned precision matrices positive semidefinite.

## API

```@docs
DetLinear
```
