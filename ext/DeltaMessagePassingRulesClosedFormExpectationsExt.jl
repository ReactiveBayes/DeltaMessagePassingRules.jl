# The natural-gradient targets in closed form: loaded with ClosedFormExpectations, whose gradient
# of an expectation, `∇ E_q[ℓ] = E_q[ℓ(x) ∇ log q(x)]` (the Williams product), gives the target,
# for an integrand `ℓ` from `closed_form_integrand`.
module DeltaMessagePassingRulesClosedFormExpectationsExt

using DeltaMessagePassingRules, ExponentialFamily, BayesBase, Distributions
using DeltaMessagePassingRules: PulledBack, PushforwardMessage, is_proper_message
using MessagePassingRulesBase: NodeFunctionLogPdf
using ClosedFormExpectations: ClosedFormExpectations, ClosedFormExpectation, LogGammaKernel

# A Gamma message of shape `a` and rate `b` pulled back through `λ = eᶻ` is `(a - 1) z - b eᶻ`, the
# kernel `LogGammaKernel(1 / b, a - 1)`, for any shape: a Poisson count of zero gives `a = 1`
function DeltaMessagePassingRules.closed_form_integrand(
        message::NodeFunctionLogPdf{<:PulledBack{typeof(exp), <:GammaDistributionsFamily}}
    )
    outbound = message.logpdf.outbound
    return LogGammaKernel(scale(outbound), shape(outbound) - 1)
end

# A normal message (proper or improper, in natural parameters `(ξ, w)`) pushed forward through
# `λ = eᶻ` has log-density `(ξ - 1) log λ - (w / 2) (log λ)²`, whose natural-gradient target at a
# Gamma belief has a closed form: `LogNormalKernel(ξ, w)` when available in ClosedFormExpectations,
# or `LogNormal(m, σ)` for proper messages on older versions.
function DeltaMessagePassingRules.closed_form_integrand(
        message::PushforwardMessage{typeof(exp), <:Tuple{UnivariateNormalDistributionsFamily}}
    )
    d = only(message.inputs)
    if isdefined(ClosedFormExpectations, :LogNormalKernel)
        ξ, w = weightedmean_precision(d)
        return ClosedFormExpectations.LogNormalKernel(float(ξ), float(w))
    end
    is_proper_message(d) || return nothing
    return LogNormal(float(mean(d)), float(std(d)))
end

# A proper Gamma message pushed forward through `z = log λ` has log-density `a z - b eᶻ` (with the
# Jacobian `eᶻ`), the kernel `LogGammaKernel(1 / b, a)`, whose target at a normal belief has a
# closed form.
function DeltaMessagePassingRules.closed_form_integrand(
        message::PushforwardMessage{typeof(log), <:Tuple{GammaDistributionsFamily}}
    )
    d = only(message.inputs)
    is_proper_message(d) || return nothing
    return LogGammaKernel(scale(d), shape(d))
end

# At a Gaussian, by Bonnet's and Price's theorems: with `(∂μ, ∂σ)` the gradient in the mean and
# standard deviation, `E[ℓ''] = ∂σ / σ` and `E[ℓ'] = ∂μ`, so that `Λ⋆ = -∂σ / σ` and
# `ξ⋆ = ∂μ + Λ⋆ m`
function DeltaMessagePassingRules.closed_form_target(ℓ, q::UnivariateNormalDistributionsFamily)
    m, v = mean_var(q)
    normal = Normal(float(m), sqrt(float(v)))
    BayesBase.supports_expectation_gradient(ClosedFormExpectation(), ℓ, normal) || return nothing
    ∂μ, ∂σ = BayesBase.expectation_gradient(ClosedFormExpectation(), ℓ, normal)
    Λ = -∂σ / std(normal)
    return [∂μ + Λ * mean(normal), -Λ / 2]
end

# At a Gamma, the definition: the gradient in natural parameters is `Cov_q[T, ℓ]`
function DeltaMessagePassingRules.closed_form_target(ℓ, q::GammaDistributionsFamily)
    ef = convert(ExponentialFamilyDistribution, q)
    BayesBase.supports_expectation_gradient(ClosedFormExpectation(), ℓ, ef) || return nothing
    return fisherinformation(ef) \ collect(BayesBase.expectation_gradient(ClosedFormExpectation(), ℓ, ef))
end

end
