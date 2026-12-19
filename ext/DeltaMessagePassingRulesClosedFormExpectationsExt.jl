# The natural-gradient targets in closed form: loaded with ClosedFormExpectations, whose gradient
# of an expectation, `∇ E_q[ℓ] = E_q[ℓ(x) ∇ log q(x)]` (the Williams product), gives the target,
# for an integrand `ℓ` from `closed_form_integrand`.
module DeltaMessagePassingRulesClosedFormExpectationsExt

using DeltaMessagePassingRules, ExponentialFamily, BayesBase, Distributions
using DeltaMessagePassingRules: PulledBack, PushforwardMessage, is_proper_message, EA, SVector
using MessagePassingRulesBase: NodeFunctionLogPdf
using ClosedFormExpectations: ClosedFormExpectation, LogGammaKernel, LogNormalKernel,
    PiecewiseLinear, PiecewiseQuadraticKernel, is_strictly_monotone,
    pwl_pullback_kernel, pwl_pushforward_kernel

# A Gamma message of shape `a` and rate `b` pulled back through `λ = eᶻ` is `(a - 1) z - b eᶻ`, the
# kernel `LogGammaKernel(1 / b, a - 1)`, for any shape: a Poisson count of zero gives `a = 1`
function DeltaMessagePassingRules.closed_form_integrand(
        message::NodeFunctionLogPdf{<:PulledBack{typeof(exp), <:GammaDistributionsFamily}}
    )
    outbound = message.logpdf.outbound
    return LogGammaKernel(scale(outbound), shape(outbound) - 1)
end

# A normal message (proper or improper, in natural parameters `(ξ, w)`) pushed forward through
# `λ = eᶻ` has log-density `(ξ - 1) log λ - (w / 2) (log λ)²`, the kernel `LogNormalKernel(ξ, w)`,
# whose natural-gradient target at a Gamma belief has a closed form.
function DeltaMessagePassingRules.closed_form_integrand(
        message::PushforwardMessage{typeof(exp), <:Tuple{UnivariateNormalDistributionsFamily}}
    )
    ξ, w = weightedmean_precision(only(message.inputs))
    return LogNormalKernel(float(ξ), float(w))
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

# A Gaussian message (proper or improper) pulled back through a `PiecewiseLinear` activation
# `y = f(x)` has log-density `ξ f(x) - (w / 2) f(x)²`, a `PiecewiseQuadraticKernel` whose
# natural-gradient target at a normal belief has an exact closed form.
function DeltaMessagePassingRules.closed_form_integrand(
        message::NodeFunctionLogPdf{<:PulledBack{<:PiecewiseLinear, <:UnivariateNormalDistributionsFamily}}
    )
    ξ, w = weightedmean_precision(message.logpdf.outbound)
    return pwl_pullback_kernel(message.logpdf.f, float(ξ), float(w))
end

# Direct monotonicity and pushforward log-density for a strictly monotone `PiecewiseLinear` on a
# univariate Gaussian: avoids ForwardDiff probes and builds the exact `PiecewiseQuadraticKernel`
# once (proper or improper).
function DeltaMessagePassingRules.monotone_pushforward(
        f::PiecewiseLinear,
        inputs::Tuple{UnivariateNormalDistributionsFamily},
    )
    d = only(inputs)
    (is_strictly_monotone(f) && is_proper_message(d)) || return nothing
    return (; input = d, f, domain = EA.RealLine(), g = f, u0 = float(mean(d)), s = float(std(d)))
end

function DeltaMessagePassingRules.log_density(
        f::PiecewiseLinear,
        inputs::Tuple{UnivariateNormalDistributionsFamily},
        backend,
        monotone = DeltaMessagePassingRules.monotone_pushforward(f, inputs),
    )
    if is_strictly_monotone(f)
        d = only(inputs)
        if is_proper_message(d)
            m, v = mean_var(d)
            mf, vf = float(m), float(v)
            ξ = mf / vf
            w = inv(vf)
            off = -0.5 * log(2π * vf) - mf * mf / (2 * vf)
            return pwl_pushforward_kernel(f, ξ, w, off)
        end
        ξ, w = weightedmean_precision(d)
        return pwl_pushforward_kernel(f, float(ξ), float(w))
    end
    return invoke(
        DeltaMessagePassingRules.log_density,
        Tuple{Any, Any, Any, Any},
        f, inputs, backend, monotone,
    )
end

# A Gaussian message (proper or improper) pushed forward through a strictly monotone
# `PiecewiseLinear` activation `y = f(x)` has log-density `ξ g(y) - (w / 2) g(y)² + log |g'(y)|`
# with `g = f⁻¹`, a `PiecewiseQuadraticKernel` whose target at a normal belief has a closed form.
function DeltaMessagePassingRules.closed_form_integrand(
        message::PushforwardMessage{<:PiecewiseLinear, <:Tuple{UnivariateNormalDistributionsFamily}}
    )
    message.density isa PiecewiseQuadraticKernel && return message.density
    is_strictly_monotone(message.f) || return nothing
    ξ, w = weightedmean_precision(only(message.inputs))
    return pwl_pushforward_kernel(message.f, float(ξ), float(w))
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
    return SVector(∂μ + Λ * mean(normal), -Λ / 2)
end

# At a Gamma, the definition: the gradient in natural parameters is `Cov_q[T, ℓ]`
function DeltaMessagePassingRules.closed_form_target(ℓ, q::GammaDistributionsFamily)
    ef = convert(ExponentialFamilyDistribution, q)
    BayesBase.supports_expectation_gradient(ClosedFormExpectation(), ℓ, ef) || return nothing
    return fisherinformation(ef) \ collect(BayesBase.expectation_gradient(ClosedFormExpectation(), ℓ, ef))
end

end
