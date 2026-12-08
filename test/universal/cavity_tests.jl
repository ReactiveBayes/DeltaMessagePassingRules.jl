# Cavity propagation: `MomentForm`, the sites `proj(m · c) / c` against a cavity, proper or not,
# the pull-back of a message in weighted-mean form, and `cavity_energy`, EP's term of a node that
# sends a raw message.

@testitem "moment_form: closed forms pass, and products are moment-matched" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: MomentForm, moment_form
    import ExpectationApproximations as EA
    for d in (NormalMeanVariance(1.0, 2.0), Gamma(2.0, 1.0), PointMass(1.0))
        result = moment_form(MomentForm(), d)
        @test result.distribution === d && result.method === :closed_form
    end
    # a Gaussian prior and a Poisson likelihood of the log-rate: against `moment_matching`
    product = ProductOf(NormalMeanVariance(0.0, 1.0), NodeFunctionLogPdf(x -> 3x - exp(x)))
    result = moment_form(MomentForm(points = 30), product)
    reference = EA.moment_matching(x -> logpdf(product, x), 0.0; backend = EA.GaussHermite(30))
    @test result.distribution isa NormalMeanVariance && result.method === :moment_matching
    @test mean(result.distribution) ≈ mean(reference.distribution) && var(result.distribution) ≈ var(reference.distribution)
    @test result.logZ ≈ reference.logZ && result.mode ≈ reference.mean
    @test_throws ArgumentError MomentForm(nomode = :drop)
end

@testitem "MomentForm: its quadrature, built once, or any backend with a point set" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: MomentForm, site
    import ExpectationApproximations as EA
    @test MomentForm(points = 7).backend isa EA.GaussHermite
    # a Gaussian likelihood of x₁ against a cavity indefinite in x₁: the tilted density is a
    # Gaussian, whose moments a rule exact to degree 3 gets, so the site is the likelihood's
    y, r = 0.8, 0.1
    raw = NodeFunctionLogPdf(x -> -(y - x[1])^2 / (2r))
    cavity = MvNormalWeightedMeanPrecision([0.1, -0.4], [-0.3 0.2; 0.2 2.0])
    for backend in (EA.SphericalRadialCubature(), EA.GenUnscented())
        result = site(MomentForm(backend = backend), raw, cavity)
        ξ, Λ = weightedmean_precision(result.site)
        @test Λ ≈ [1 / r 0.0; 0.0 0.0] atol = 1.0e-8
        @test ξ ≈ [y / r, 0.0] atol = 1.0e-8
    end
end

@testitem "site: closed messages are their own, raw ones are projections less the cavity" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, site
    import ExpectationApproximations as EA

    cavity = NormalWeightedMeanPrecision(0.5, 2.0)
    gaussian = NormalMeanVariance(1.0, 3.0)
    @test site(LaplaceForm(), gaussian, cavity).site === gaussian
    @test site(LaplaceForm(), PointMass(1.0), cavity).outcome.method === :closed_form
    raw = NodeFunctionLogPdf(x -> 2x - exp(x))
    # against a cavity that is not a Gaussian, the message passes
    passed = site(LaplaceForm(), raw, Gamma(2.0, 1.0))
    @test passed.site === raw && passed.outcome.method === :passed

    # Laplace: the site is the second-order expansion of log f at the tilted mode
    result = site(LaplaceForm(), raw, cavity)
    x̂ = result.outcome.mode
    @test result.site isa NormalWeightedMeanPrecision && result.outcome.method === :laplace
    g, h = ForwardDiff.derivative(x -> 2x - exp(x), x̂), ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> 2y - exp(y), x), x̂)
    ξs, ws = weightedmean_precision(result.site)
    @test ws ≈ -h && ξs ≈ g - h * x̂
    # the mode of the tilted density: log f + the cavity's kernel
    @test 2 - exp(x̂) + 0.5 - 2.0 * x̂ ≈ 0 atol = 1.0e-8

    # moment matching: site · cavity has the tilted density's moments
    result = site(MomentForm(points = 30), raw, cavity)
    q = prod(PreserveTypeProd(Distribution), result.site, cavity)
    reference = EA.moment_matching(x -> 2x - exp(x) + 0.5x - x^2, 0.0; backend = EA.GaussHermite(30))
    @test mean(q) ≈ mean(reference.distribution) && var(q) ≈ var(reference.distribution)
end

@testitem "site: a raw message passes until a cavity forms, and a raw cavity is seeded by Laplace" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, NaturalGradientForm, site, laplace_form
    # A count's message towards its log-rate, alone and with another count's
    raw = NodeFunctionLogPdf(x -> 3x - exp(x))
    other = NodeFunctionLogPdf(x -> 5x - exp(x))
    for form in (LaplaceForm(), MomentForm(), NaturalGradientForm())
        # before any other edge has a site, as under belief propagation
        passed = site(form, raw, missing)
        @test passed.site === raw && passed.outcome.method === :waiting
        # the other edges' raw messages: the cavity is their product, which is replaced by its
        # Laplace approximation, the same as a Gaussian cavity
        laplace = laplace_form(LaplaceForm(), ProductOf(other, other)).distribution
        seeded = site(form, raw, ProductOf(other, other))
        direct = site(form, raw, laplace)
        @test seeded.outcome.method === direct.outcome.method !== :passed
        @test collect(weightedmean_precision(seeded.site)) ≈ collect(weightedmean_precision(direct.site))
    end
    # a raw cavity with no mode passes, and so does one on another domain
    nomode = NodeFunctionLogPdf(x -> x)
    @test site(LaplaceForm(), raw, nomode).outcome.method === :passed
    @test site(LaplaceForm(), raw, ProductOf(Gamma(2.0, 1.0), NodeFunctionLogPdf(x -> -x))).outcome.method === :passed
end

@testitem "site: a tilted density with no mode gives no site" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, site
    # `5x` against the improper cavity `x²/2`: the tilted density grows without bound, and its last
    # iterate is far out, so the edge keeps its last site, `nothing`, and its last mode, whatever
    # `nomode` says; before the edge has a site, the message passes
    raw = NodeFunctionLogPdf(x -> 5x)
    cavity = NormalWeightedMeanPrecision(0.0, -1.0)
    for form in (LaplaceForm(), LaplaceForm(nomode = :leave), MomentForm(), MomentForm(nomode = :leave))
        result = site(form, raw, cavity, 0.3)
        @test result.site === nothing
        @test result.outcome.converged === false && result.outcome.mode === 0.3
        first = site(form, raw, cavity)
        @test first.site === raw && first.outcome.method === :waiting
    end
    # a projection that runs out of iterations at a maximum still gives its site, not converged
    capped = site(LaplaceForm(maxiters = 1), NodeFunctionLogPdf(x -> -(x - 3)^4), NormalMeanVariance(0.0, 1.0))
    @test capped.site isa NormalWeightedMeanPrecision && capped.outcome.converged === false
end

@testitem "site: against an improper cavity, in natural parameters" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, LinearAlgebra
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, site

    # A Gaussian likelihood of x₁ alone against a cavity singular in x₂ and indefinite overall:
    # the tilted density is proper in x₁ only through the likelihood, and the site, being exact,
    # is the likelihood's natural parameters, whatever the cavity.
    y, r = 0.8, 0.1
    raw = NodeFunctionLogPdf(x -> -(y - x[1])^2 / (2r))
    for W in ([0.5 0.0; 0.0 2.0], [-0.3 0.0; 0.0 2.0])
        cavity = MvNormalWeightedMeanPrecision([0.1, -0.4], W)
        for form in (LaplaceForm(), MomentForm())
            result = site(form, raw, cavity)
            ξ, Λ = weightedmean_precision(result.site)
            @test Λ ≈ [1 / r 0.0; 0.0 0.0] atol = 1.0e-6
            @test ξ ≈ [y / r, 0.0] atol = 1.0e-6
        end
    end
end

@testitem "ExpectationRuleFallback: a weighted-mean message on out pulls back as its kernel" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, IndexedTarget, Target, call_fallback, unwrap_fallback
    import ExpectationApproximations as EA
    struct Fn{F}
        f::F
    end
    MessagePassingRulesBase.getnodefn(node::Fn, ::Target{:out}) = node.f
    ctx = RuleContext(node = Fn(sin), expectation = EA.EADefault())
    # an indefinite message, which has no log-density
    outbound = MvNormalWeightedMeanPrecision([0.3, 0.1], [1.0 0.0; 0.0 -0.5])
    f(x) = [sin(x), x]
    ctx = RuleContext(node = Fn(f), expectation = EA.EADefault())
    message, _ = unwrap_fallback(call_fallback(DeltaMessagePassingRules.ExpectationRuleFallback(), DeltaFn{typeof(f)}, IndexedTarget(:in, 1), nothing, ctx, RuleArgs(m = (out = outbound, in = (nothing,)))))
    for x in (-0.5, 0.2, 1.0)
        z = f(x)
        @test logpdf(message, x) ≈ 0.3 * z[1] + 0.1 * z[2] - (z[1]^2 - 0.5 * z[2]^2) / 2
    end
end

@testitem "cavity_energy: in the unconstrained coordinates of a constrained variable" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, unwrap_outcome
    using SpecialFunctions: loggamma, logbeta
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, cavity_energy
    import ExpectationApproximations as EA

    # A Gaussian observation with an unknown precision τ, whose cavity is a Gamma, and a Bernoulli
    # observation of p, whose cavity is a Beta: the integrals are taken in log τ and logit p, where
    # the node is never evaluated outside its support, and equal the exact ones
    struct PrecisionObservation{T}
        τ::T
    end
    BayesBase.logpdf(d::PrecisionObservation, y) = (log(d.τ) - log(2π) - d.τ * y^2) / 2
    @define_factor_node(node = PrecisionObservation, type = Stochastic, interfaces = [:out, :τ])
    struct CoinObservation{P}
        p::P
    end
    BayesBase.logpdf(d::CoinObservation, y) = y * log(d.p) + (1 - y) * log(1 - d.p)
    @define_factor_node(node = CoinObservation, type = Stochastic, interfaces = [:out, :p])

    ctx = RuleContext(expectation = EA.EADefault())
    y = 1.3
    cavity, q = Gamma(2.0, 1.0), Gamma(2.5, 1 / (1 + y^2 / 2))
    logZ = loggamma(2.5) - 2.5 * log(1 + y^2 / 2) - log(2π) / 2
    args = RuleArgs(m = (out = PointMass(y), τ = cavity), q = (out = PointMass(y), τ = q))
    expected = -logZ + BayesBase.expectation(EA.EADefault(), τ -> logpdf(cavity, τ), q)
    coin, coin_q = Beta(2.0, 3.0), Beta(3.0, 3.0)
    coin_args = RuleArgs(m = (out = PointMass(1), p = coin), q = (out = PointMass(1), p = coin_q))
    coin_expected = -(logbeta(3.0, 3.0) - logbeta(2.0, 3.0)) + BayesBase.expectation(EA.EADefault(), p -> logpdf(coin, p), coin_q)
    for (form, rtol) in ((MomentForm(), 1.0e-4), (LaplaceForm(), 5.0e-2))
        F, outcome = unwrap_outcome(cavity_energy(form, PrecisionObservation, ctx, args))
        @test outcome.converged
        @test F ≈ expected rtol = rtol
        G, _ = unwrap_outcome(cavity_energy(form, CoinObservation, ctx, coin_args))
        @test G ≈ coin_expected rtol = rtol
    end
end

@testitem "cavity_energy: EP's term, against Gaussian integrals" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, unwrap_outcome, call_energy_fallback
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, cavity_energy
    import ExpectationApproximations as EA

    # `out ~ Lik(x)`: a Gaussian log-density of the observation `out` with mean `x`, variance 0.5
    struct Lik{X}
        x::X
    end
    BayesBase.logpdf(d::Lik, y) = -(y - d.x)^2 / (2 * 0.5) - log(2π * 0.5) / 2
    @define_factor_node(node = Lik, type = Stochastic, interfaces = [:out, :x])

    # With an observed out and a Gaussian cavity N(m, v), log ∫ f c = log N(y | m, v + 0.5) for the
    # normalised cavity; and the marginal q is the exact posterior.
    y, m, v = 1.2, 0.3, 2.0
    cavity = NormalMeanVariance(m, v)
    q = NormalMeanVariance((m * 0.5 + y * v) / (v + 0.5), v * 0.5 / (v + 0.5))
    ctx = RuleContext(expectation = EA.EADefault())
    args = RuleArgs(m = (out = PointMass(y), x = cavity), q = (out = PointMass(y), x = q))
    # the cavity enters as its kernel: its normaliser cancels between the two parts
    ξ, w = weightedmean_precision(cavity)
    kernel_normaliser = (log(2π / w) + ξ^2 / w) / 2
    expected = -(logpdf(Normal(m, sqrt(v + 0.5)), y) + kernel_normaliser) + (ξ * mean(q) - w * (var(q) + mean(q)^2) / 2)
    for form in (LaplaceForm(), MomentForm())
        F, outcome = unwrap_outcome(cavity_energy(form, Lik, ctx, args))
        @test F ≈ expected rtol = 1.0e-8
        @test outcome.converged
        # through the fallback, given messages
        energy, _ = unwrap_outcome(call_energy_fallback(DeltaMessagePassingRules.ExpectationRuleFallback(form), Lik, nothing, ctx, args))
        @test energy ≈ F
    end
    # without messages, the average energy as before
    @test call_energy_fallback(DeltaMessagePassingRules.ExpectationRuleFallback(LaplaceForm()), Lik, nothing, ctx, RuleArgs(q = (out = PointMass(y), x = q))) isa Real

    # A deterministic node, out = 2x: ∫ c_out(2x) c_in(x) dx with both cavities as kernels
    struct Fn{F}
        f::F
    end
    MessagePassingRulesBase.getnodefn(node::Fn, ::Target{:out}) = node.f
    double(x) = 2x
    c_out, c_in = NormalWeightedMeanPrecision(0.4, 1.5), NormalWeightedMeanPrecision(-0.2, 0.8)
    q_out, q_in = NormalMeanVariance(0.1, 0.3), NormalMeanVariance(0.05, 0.1)
    ctx = RuleContext(node = Fn(double), expectation = EA.EADefault())
    args = RuleArgs(m = (out = c_out, in = (c_in,)), q = (out = q_out, in = (q_in,)))
    # exponent (2·0.4 - 0.2) x - (4·1.5 + 0.8) x²/2: a Gaussian integral
    a, b = 2 * 0.4 - 0.2, 4 * 1.5 + 0.8
    integral = (log(2π / b) + a^2 / b) / 2
    cross(q, c) = ((ξ, w) = weightedmean_precision(c); ξ * mean(q) - w * (var(q) + mean(q)^2) / 2)
    F, _ = unwrap_outcome(cavity_energy(MomentForm(), DeltaFn{typeof(double)}, ctx, args))
    @test F ≈ -integral + cross(q_out, c_out) + cross(q_in, c_in) rtol = 1.0e-8
end

@testitem "PushforwardMessage: the domain of its image, and derivatives through its inverse" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff
    import DeltaMessagePassingRules: PushforwardMessage, LaplaceForm, laplace_form
    import ExpectationApproximations as EA
    # a normal through `exp`, a log-normal on the positive numbers, whose density is computed by
    # inverting `exp` by bisection: its derivatives are the log-normal's
    message = PushforwardMessage(exp, (NormalMeanVariance(0.3, 0.5),))
    @test EA.domain(message) == EA.Positive()
    reference = LogNormal(0.3, sqrt(0.5))
    for z in (0.4, 1.3, 4.0)
        @test logpdf(message, z) ≈ logpdf(reference, z)
        @test ForwardDiff.derivative(z -> logpdf(message, z), z) ≈ ForwardDiff.derivative(z -> logpdf(reference, z), z)
        @test ForwardDiff.derivative(z -> ForwardDiff.derivative(z -> logpdf(message, z), z), z) ≈
            ForwardDiff.derivative(z -> ForwardDiff.derivative(z -> logpdf(reference, z), z), z) rtol = 1.0e-6
    end
    # so a Gamma times it is projected on the positive numbers, from either side
    for product in (ProductOf(message, Gamma(11.0, 0.25)), ProductOf(Gamma(11.0, 0.25), message))
        result = laplace_form(LaplaceForm(), product)
        @test result.converged && result.distribution isa EA.TransformedGaussian
        @test result.mode ≈ laplace_form(LaplaceForm(), ProductOf(reference, Gamma(11.0, 0.25))).mode rtol = 1.0e-8
    end
    # a function that is not monotone over its input, or several inputs: not known
    @test isnothing(EA.domain(PushforwardMessage(abs2, (NormalMeanVariance(0.0, 1.0),))))
    @test isnothing(EA.domain(PushforwardMessage(+, (NormalMeanVariance(0.0, 1.0), NormalMeanVariance(0.0, 1.0)))))
end

@testitem "site: a pushforward against its output's cavity" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, LinearAlgebra
    import DeltaMessagePassingRules: LaplaceForm, MomentForm, PushforwardMessage, site, same_message, same_density

    # z = 2x, linear: the site of the pushforward is belief propagation's message, N(2m, 4v),
    # whatever the output's cavity; against none yet, the same
    double(x) = 2x
    input = NormalMeanVariance(0.3, 0.5)
    message = PushforwardMessage(double, (input,))
    expected = NormalMeanVariance(0.6, 2.0)
    for form in (LaplaceForm(), MomentForm()), cavity in (NormalWeightedMeanPrecision(0.2, 1.5), missing)
        result = site(form, message, cavity)
        ξ, w = weightedmean_precision(result.site)
        @test w ≈ 1 / var(expected) rtol = 1.0e-8
        @test ξ ≈ mean(expected) / var(expected) rtol = 1.0e-8
    end
    # a function of two coordinates, against an output cavity that is improper: the tilted
    # density is proper through the input
    first_plus(x) = x[1] + x[2]
    input = MvNormalMeanCovariance([0.1, -0.2], [0.4 0.1; 0.1 0.3])
    result = site(MomentForm(), PushforwardMessage(first_plus, (input,)), NormalWeightedMeanPrecision(0.1, -0.2))
    ξ, w = weightedmean_precision(result.site)
    @test w ≈ 1 / (0.4 + 0.3 + 2 * 0.1) rtol = 1.0e-6
    @test ξ / w ≈ -0.1 atol = 1.0e-6

    # the same message to a tolerance, for a site that need not be projected again
    @test same_message(message, PushforwardMessage(double, (NormalMeanVariance(0.3, 0.5),)))
    @test !same_message(message, PushforwardMessage(double, (NormalMeanVariance(0.3 + 1.0e-6, 0.5),)), 1.0e-10)
    @test same_message(message, PushforwardMessage(double, (NormalMeanVariance(0.3 + 1.0e-12, 0.5),)), 1.0e-10)
    @test same_density(NormalWeightedMeanPrecision(1.0, -0.5), NormalWeightedMeanPrecision(1.0, -0.5))
    @test !same_density(NormalWeightedMeanPrecision(1.0, -0.5), NormalWeightedMeanPrecision(1.0, 0.5), 1.0e-10)
end

@testmodule JointNodes begin
    using BayesBase, Distributions, MessagePassingRulesBase

    # `out ~ LogPrecisionNormal(μ, z)`: a Gaussian with mean `μ` and precision `exp(z)`, with no
    # rules, a node with two random inputs
    struct LogPrecisionNormal{M, Z} <: ContinuousUnivariateDistribution
        μ::M
        z::Z
    end
    BayesBase.logpdf(d::LogPrecisionNormal, y::Real) = (d.z - log(2π) - exp(d.z) * (y - d.μ)^2) / 2
    @define_factor_node(node = LogPrecisionNormal, type = Stochastic, interfaces = [:out, :μ, :z])
end

@testitem "TiltedJointMessage: a node with two random inputs, against a grid" tags = [:universal] setup = [JointNodes] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, call_fallback, unwrap_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, LaplaceForm, MomentForm, TiltedJointMessage, site, same_message
    import ExpectationApproximations as EA
    J = JointNodes

    y = 1.3
    cμ, cz = NormalWeightedMeanPrecision(0.2, 1.0), NormalWeightedMeanPrecision(0.0, 2.0)
    ctx = RuleContext(expectation = EA.EADefault())
    message(propagation, target, args) = first(unwrap_fallback(call_fallback(ExpectationRuleFallback(propagation), J.LogPrecisionNormal, target, nothing, ctx, args)))
    toμ = message(MomentForm(), Target(:μ), RuleArgs(m = (out = PointMass(y), z = cz)))
    toz = message(MomentForm(), Target(:z), RuleArgs(m = (out = PointMass(y), μ = cμ)))
    # under propagation, belief propagation's message; without, the expected log-density as before
    @test toμ isa TiltedJointMessage && toz isa TiltedJointMessage
    @test !(message(nothing, Target(:μ), RuleArgs(m = (out = PointMass(y), z = cz))) isa TiltedJointMessage)
    # data that comes as a marginal, as RxInfer gives an observation, is plugged in as well
    @test message(MomentForm(), Target(:μ), RuleArgs(m = (z = cz,), q = (out = PointMass(y),))) isa TiltedJointMessage
    # an input that comes as a marginal, mean field, keeps the expected log-density
    @test !(message(MomentForm(), Target(:μ), RuleArgs(m = (out = PointMass(y),), q = (z = cz,))) isa TiltedJointMessage)

    # the tilted density over (μ, z) on a fine grid
    μs, zs = range(-5, 5; length = 801), range(-6, 5; length = 801)
    logt = [logpdf(J.LogPrecisionNormal(μ, z), y) + logpdf(cμ, μ) + logpdf(cz, z) for μ in μs, z in zs]
    w = exp.(logt .- maximum(logt))
    w ./= sum(w)
    mμ, mz = sum(w .* μs), sum(w .* zs')
    vμ, vz = sum(w .* (μs .- mμ) .^ 2), sum(w .* (zs' .- mz) .^ 2)

    # each site times its cavity is the tilted density's marginal of its variable
    qμ = prod(PreserveTypeProd(Distribution), site(MomentForm(points = 30), toμ, cμ).site, cμ)
    qz = prod(PreserveTypeProd(Distribution), site(MomentForm(points = 30), toz, cz).site, cz)
    @test mean(qμ) ≈ mμ atol = 1.0e-4
    @test var(qμ) ≈ vμ rtol = 1.0e-3
    @test mean(qz) ≈ mz atol = 1.0e-4
    @test var(qz) ≈ vz rtol = 1.0e-3

    # Laplace: the variable's block of the joint Laplace approximation
    joint = EA.laplace(v -> logpdf(J.LogPrecisionNormal(v[1], v[2]), y) + logpdf(cμ, v[1]) + logpdf(cz, v[2]), [0.0, 0.0])
    qμ = prod(PreserveTypeProd(Distribution), site(LaplaceForm(), toμ, cμ).site, cμ)
    @test mean(qμ) ≈ mean(joint.distribution)[1] atol = 1.0e-8
    @test var(qμ) ≈ cov(joint.distribution)[1, 1] rtol = 1.0e-6

    # its log-density, where a variable projects it as a product: the factor integrated against
    # the other input's message
    for μ in (-0.5, 0.4)
        reference = log(sum(z -> exp(logpdf(J.LogPrecisionNormal(μ, z), y) + logpdf(cz, z)), zs) * step(zs))
        @test logpdf(toμ, μ) ≈ reference rtol = 1.0e-3
    end
    # the same message again is the same, and against a missing cavity it passes as it is
    @test same_message(toμ, message(MomentForm(), Target(:μ), RuleArgs(m = (out = PointMass(y), z = cz))), 1.0e-10)
    @test !same_message(toμ, toz)
    passed = site(MomentForm(), toμ, missing)
    @test passed.site === toμ && passed.outcome.method === :waiting
end

@testitem "TiltedJointMessage: a deterministic node's pull-back to one of two inputs" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, IndexedTarget, call_fallback, unwrap_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, MomentForm, TiltedJointMessage, site
    import ExpectationApproximations as EA
    struct Fn{F}
        f::F
    end
    MessagePassingRulesBase.getnodefn(node::Fn, ::Target{:out}) = node.f
    product(a, b) = a * b
    ctx = RuleContext(node = Fn(product), expectation = EA.EADefault())
    # out = a·b observed through a Gaussian message on out, b's message a Gaussian about 1 (a broad
    # one would leave a ridge along a·b = 1.5, which no Gaussian resolves)
    outbound, ca, cb = NormalMeanVariance(1.5, 0.2), NormalWeightedMeanPrecision(0.5, 1.0), NormalWeightedMeanPrecision(25.0, 25.0)
    args = RuleArgs(m = (out = outbound, in = (nothing, cb)))
    toa, _ = unwrap_fallback(call_fallback(ExpectationRuleFallback(MomentForm()), DeltaFn{typeof(product)}, IndexedTarget(:in, 1), nothing, ctx, args))
    @test toa isa TiltedJointMessage
    as, bs = range(-6, 6; length = 801), range(-6, 6; length = 801)
    logt = [logpdf(outbound, a * b) + logpdf(ca, a) + logpdf(cb, b) for a in as, b in bs]
    w = exp.(logt .- maximum(logt))
    w ./= sum(w)
    ma = sum(w .* as)
    va = sum(w .* (as .- ma) .^ 2)
    qa = prod(PreserveTypeProd(Distribution), site(MomentForm(points = 30), toa, ca).site, ca)
    @test mean(qa) ≈ ma atol = 1.0e-4
    @test var(qa) ≈ va rtol = 1.0e-3
end

@testitem "PushforwardMessage: domain queries reuse the density's monotonicity analysis" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff
    import DeltaMessagePassingRules: PushforwardMessage
    import ExpectationApproximations as EA

    calls = Ref(0)
    counted(f) = x -> begin
        x isa ForwardDiff.Dual && (calls[] += 1)
        f(x)
    end
    for (f, expected) in ((exp, EA.Positive()), (abs2, nothing))
        message = PushforwardMessage(counted(f), (NormalMeanVariance(0.0, 1.0),))
        @test calls[] > 0
        calls[] = 0
        for _ in 1:3
            @test EA.domain(message) == expected
        end
        @test calls[] == 0
    end

    # An error in the analysis is still deferred until the density or domain is requested.
    struct UnsupportedDomain <: ContinuousUnivariateDistribution end
    EA.domain(::UnsupportedDomain) = error("unsupported domain")
    message = PushforwardMessage(exp, (UnsupportedDomain(),))
    @test_throws "unsupported domain" logpdf(message, 1.0)
    @test_throws "unsupported domain" EA.domain(message)
end

@testitem "TiltedJointMessage: discrete messages by exact summation, and other messages by expectation" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, LogExpFunctions, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, call_fallback, unwrap_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, LaplaceForm, MomentForm, NaturalGradientForm, TiltedJointMessage, site, same_message
    import ExpectationApproximations as EA

    struct TestSigmoid{T}
        logit::T
    end
    BayesBase.logpdf(d::TestSigmoid, y) = y * d.logit - log1pexp(d.logit)
    @define_factor_node(node = TestSigmoid, type = Stochastic, interfaces = [:out, :logit])

    struct TestDiscreteSigmoid{T} <: DiscreteUnivariateDistribution
        logit::T
    end
    Distributions.logpdf(d::TestDiscreteSigmoid, y::Real) = y * d.logit - log1pexp(d.logit)
    Base.minimum(::TestDiscreteSigmoid) = 0
    Base.maximum(::TestDiscreteSigmoid) = 1
    @define_factor_node(node = TestDiscreteSigmoid, type = Stochastic, interfaces = [:out, :logit])

    struct TestNormalPrec{M, T}
        μ::M
        τ::T
    end
    BayesBase.logpdf(d::TestNormalPrec, y) = (log(d.τ) - log(2π) - d.τ * (y - d.μ)^2) / 2
    @define_factor_node(node = TestNormalPrec, type = Stochastic, interfaces = [:out, :μ, :τ])

    ctx = RuleContext(expectation = EA.EADefault(16))
    msg(prop, node, target, args) = first(unwrap_fallback(call_fallback(ExpectationRuleFallback(prop), node, target, nothing, ctx, args)))

    # 1. Uniform Bernoulli(0.5) on TestSigmoid: exact sum-product cancels to a flat message under all propagation forms
    cavity = NormalWeightedMeanPrecision(1.2, 0.8)
    for form in (NaturalGradientForm(alpha = 1.0, beta = 0.0), LaplaceForm(), MomentForm())
        m = msg(form, TestSigmoid, Target(:logit), RuleArgs(m = (out = Bernoulli(0.5),)))
        @test m isa TiltedJointMessage
        for z in (-3.0, 0.0, 2.5)
            @test logpdf(m, z) ≈ log(0.5) atol = 1.0e-12
        end
        s = site(form, m, cavity).site
        ξ, w = weightedmean_precision(s)
        @test abs(ξ) < 1.0e-9
        @test abs(w) < 1.0e-9
    end

    # 2. Non-uniform Bernoulli(0.8): exact marginal log(0.8 σ(z) + 0.2 (1 - σ(z)))
    m_ng = msg(NaturalGradientForm(alpha = 1.0, beta = 0.0), TestSigmoid, Target(:logit), RuleArgs(m = (out = Bernoulli(0.8),)))
    @test m_ng isa TiltedJointMessage
    for z in (-2.0, 0.5, 3.0)
        @test logpdf(m_ng, z) ≈ log(0.8 * logistic(z) + 0.2 * (1 - logistic(z))) atol = 1.0e-12
    end
    # Discrete equality in same_message (Categorical holds a Vector)
    m_cat1 = msg(NaturalGradientForm(), TestSigmoid, Target(:logit), RuleArgs(m = (out = Categorical([0.3, 0.7]),)))
    m_cat2 = msg(NaturalGradientForm(), TestSigmoid, Target(:logit), RuleArgs(m = (out = Categorical([0.3, 0.7]),)))
    @test same_message(m_cat1, m_cat2)

    # 2b. Forward BP message of a finite DiscreteUnivariateDistribution node towards :out is an exact closed-form DiscreteNonParametric
    m_fwd = msg(NaturalGradientForm(), TestDiscreteSigmoid, Target(:out), RuleArgs(m = (logit = NormalMeanVariance(1.0, 2.0),)))
    @test m_fwd isa DiscreteNonParametric
    p_ref = first(EA.mean_cov(EA.GaussHermite(16), logistic, NormalMeanVariance(1.0, 2.0)))
    @test mean(m_fwd) ≈ p_ref atol = 1.0e-8

    # 2c. Where that message cannot be a finite DiscreteNonParametric, it stays the TiltedJointMessage:
    # the node rejects the mean of its parameter, has no bounds, or has an unbounded support
    struct TestCheckedSigmoid{T} <: DiscreteUnivariateDistribution
        logit::T
        TestCheckedSigmoid(logit::T) where {T} = abs(logit) > 10 ? throw(DomainError(logit)) : new{T}(logit)
    end
    Distributions.logpdf(d::TestCheckedSigmoid, y::Real) = y * d.logit - log1pexp(d.logit)
    Base.minimum(::TestCheckedSigmoid) = 0
    Base.maximum(::TestCheckedSigmoid) = 1
    @define_factor_node(node = TestCheckedSigmoid, type = Stochastic, interfaces = [:out, :logit])
    struct TestUnboundedSigmoid{T} <: DiscreteUnivariateDistribution
        logit::T
    end
    Distributions.logpdf(d::TestUnboundedSigmoid, y::Real) = y * d.logit - log1pexp(d.logit)
    @define_factor_node(node = TestUnboundedSigmoid, type = Stochastic, interfaces = [:out, :logit])
    struct TestCountingSigmoid{T} <: DiscreteUnivariateDistribution
        logit::T
    end
    Distributions.logpdf(d::TestCountingSigmoid, y::Real) = y * d.logit - log1pexp(d.logit)
    Base.minimum(::TestCountingSigmoid) = 0
    Base.maximum(::TestCountingSigmoid) = Inf
    @define_factor_node(node = TestCountingSigmoid, type = Stochastic, interfaces = [:out, :logit])
    for (node, logit) in ((TestCheckedSigmoid, NormalMeanVariance(20.0, 1.0)), (TestUnboundedSigmoid, NormalMeanVariance(1.0, 2.0)), (TestCountingSigmoid, NormalMeanVariance(1.0, 2.0)))
        @test msg(NaturalGradientForm(), node, Target(:out), RuleArgs(m = (logit = logit,))) isa TiltedJointMessage
    end
    @test DeltaMessagePassingRules.is_proper_message(GammaShapeRate(2.0, 1.0))
    @test !DeltaMessagePassingRules.is_proper_message(GammaShapeRate(-1.0, 1.0))
    @test DeltaMessagePassingRules.is_proper_message(convert(ExponentialFamilyDistribution, Gamma(2.0, 1.0)))

    # 3. A continuous message that is not a Gaussian, a Gamma precision, keeps the expected
    # log-density under every form (RxInfer reports it as `:expectation_over_messages`): between two
    # means it differs by E[τ] times half the difference of the squared residuals
    α, β, y = 3.0, 2.0, 1.5
    for form in (NaturalGradientForm(), LaplaceForm(), MomentForm())
        m_gamma = msg(form, TestNormalPrec, Target(:μ), RuleArgs(m = (out = PointMass(y), τ = GammaShapeRate(α, β))))
        @test !(m_gamma isa TiltedJointMessage)
        @test logpdf(m_gamma, 0.5) - logpdf(m_gamma, 1.0) ≈ -(α / β) * ((y - 0.5)^2 - (y - 1.0)^2) / 2 rtol = 1.0e-6
    end

    # 4. Explicit mean-field (marginal in args.q) still works as expected
    m_mf = msg(LaplaceForm(), TestNormalPrec, Target(:μ), RuleArgs(m = (out = PointMass(1.5),), q = (τ = Gamma(3.0, 0.5),)))
    @test !(m_mf isa TiltedJointMessage)
    @test isfinite(logpdf(m_mf, 1.0))
end

@testitem "PushforwardMessage and DeltaFn: the monotonicity check, and the messages of DeltaFn and of function nodes" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, InverseFunctions, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, IndexedTarget, call_fallback, unwrap_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, NaturalGradientForm, PushforwardMessage, PulledBack, is_monotone, message_logdensity
    import ExpectationApproximations as EA

    hlr(x) = 0.675 * x + 0.325 * sqrt(x * x + 0.09) - 0.325 * 0.3
    hlr_inv(y) = (yt = y + 0.325 * 0.3; (0.675 * yt - 0.325 * sqrt(yt * yt + 0.35 * 0.09)) / 0.35)
    InverseFunctions.inverse(::typeof(hlr)) = hlr_inv

    @test is_monotone(hlr, 0.2, 1.0)
    @test is_monotone(x -> -hlr(x), 0.2, 1.0)
    @test is_monotone(tanh, 0.0, 0.5)
    @test !is_monotone(x -> x^2, 0.0, 1.0)
    @test !is_monotone(x -> x / (1 + exp(-x)), 0.0, 1.0)
    @test !is_monotone(x -> max(x, 0.0), 0.0, 1.0)
    @test !is_monotone(x -> [x, x], 0.0, 1.0)
    @test !is_monotone(x -> sqrt(x - 1.0), 0.0, 1.0)
    @test !is_monotone(hlr, 0.0, 0.0)

    input = NormalWeightedMeanPrecision(0.3, 2.0)
    inverse = PushforwardMessage(hlr, (input,), EA.EADefault(9))
    x0 = hlr_inv(0.4)
    @test logpdf(inverse, 0.4) ≈ logpdf(input, x0) - log(0.675 + 0.325 * x0 / sqrt(x0 * x0 + 0.09)) rtol = 1.0e-12
    cubic(x) = x + 0.1 * x^3
    bisected = PushforwardMessage(cubic, (Gamma(3.0, 1.0),), EA.EADefault(9))
    @test logpdf(bisected, cubic(2.0)) ≈ logpdf(Gamma(3.0, 1.0), 2.0) - log(1 + 0.3 * 2.0^2) rtol = 1.0e-10

    struct NodeOf{F}
        f::F
    end
    MessagePassingRulesBase.getnodefn(node::NodeOf, ::Target{:out}) = node.f
    fallback = ExpectationRuleFallback(NaturalGradientForm(backend = EA.GaussHermite(9)))
    ctx = RuleContext(node = NodeOf(hlr), expectation = EA.EADefault(9))
    out, _ = unwrap_fallback(call_fallback(fallback, DeltaFn{typeof(hlr)}, Target(:out), nothing, ctx, RuleArgs(m = (in = (input,),))))
    @test out isa PushforwardMessage
    @test logpdf(out, 0.4) ≈ logpdf(inverse, 0.4) rtol = 1.0e-12
    back, _ = unwrap_fallback(call_fallback(fallback, DeltaFn{typeof(hlr)}, IndexedTarget(:in, 1), nothing, ctx, RuleArgs(m = (out = input,))))
    @test back.logpdf isa PulledBack
    @test logpdf(back, 0.5) ≈ message_logdensity(input, hlr(0.5)) rtol = 1.0e-12

    # a node that is a function, as `-` or `dot` are, which the engine passes as itself rather than
    # as a type
    difference(a, b) = a - b
    @define_factor_node(node = difference, type = Deterministic, interfaces = [:out, :in1, :in2])
    struct DifferenceNode end
    MessagePassingRulesBase.getnodefn(::DifferenceNode, ::Target{:out}) = difference
    ctx = RuleContext(node = DifferenceNode(), expectation = EA.EADefault(9))
    for propagation in (nothing, NaturalGradientForm(backend = EA.GaussHermite(9)))
        answer = call_fallback(ExpectationRuleFallback(propagation), difference, Target(:out), nothing, ctx, RuleArgs(m = (in1 = NormalMeanVariance(0.0, 1.0), in2 = Gamma(3.0, 0.5))))
        @test !isnothing(answer)
        message, _ = unwrap_fallback(answer)
        @test isfinite(logpdf(message, -1.0))
    end
end

@testitem "TiltedJointMessage: prepared log-density, duals, product sets, and allocations" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff
    import DeltaMessagePassingRules: TiltedJointMessage, log_density_function
    import ExpectationApproximations as EA

    # 1. Single-free Gaussian input (stochastic node): matches EA.tilted_mean_cov to machine precision
    # and the analytic integral log N(y | x + m_b, 1 + v_b) to GaussHermite(16) accuracy
    f_gauss(; out, a, b) = logpdf(Normal(a + b, 1.0), out)
    d_b = NormalWeightedMeanPrecision(0.4, 0.5)
    tjm_gauss = TiltedJointMessage(f_gauss, nothing, (PointMass(1.5), nothing, d_b), (:out, :a, :b), 2, EA.EADefault())
    lp_gauss = log_density_function(tjm_gauss)
    m_b, v_b = mean_var(d_b)
    ref_gauss(x) = first(EA.tilted_mean_cov(EA.EADefault(), b -> f_gauss(out = 1.5, a = x, b = b), d_b))
    for x in (-1.0, 0.5, 2.3)
        expected = logpdf(Normal(x + m_b, sqrt(1.0 + v_b)), 1.5)
        @test lp_gauss(x) ≈ ref_gauss(x) rtol = 1.0e-12
        @test logpdf(tjm_gauss, x) ≈ ref_gauss(x) rtol = 1.0e-12
        @test lp_gauss(x) ≈ expected rtol = 1.0e-4
        # ForwardDiff derivative matches tilted_mean_cov's derivative to 1e-12 (including changing max terms)
        @test ForwardDiff.derivative(lp_gauss, x) ≈ ForwardDiff.derivative(ref_gauss, x) rtol = 1.0e-12
        @test ForwardDiff.derivative(y -> logpdf(tjm_gauss, y), x) ≈ ForwardDiff.derivative(ref_gauss, x) rtol = 1.0e-12
        @test ForwardDiff.derivative(lp_gauss, x) ≈ (1.5 - (x + m_b)) / (1.0 + v_b) rtol = 2.0e-3
    end
    eval_alloc(lp, x) = @allocated lp(x)
    eval_alloc(lp_gauss, 0.5)
    @test eval_alloc(lp_gauss, 0.5) == 0

    # 2. Single-free discrete input, including a degenerate zero-weight outcome
    f_disc(; out, x, z) = z ? logpdf(Normal(x + 1.0, 1.0), out) : logpdf(Normal(x - 1.0, 1.0), out)
    for p in (0.3, 1.0, 0.0)
        tjm_disc = TiltedJointMessage(f_disc, nothing, (PointMass(0.7), nothing, Bernoulli(p)), (:out, :x, :z), 2, EA.EADefault())
        lp_disc = log_density_function(tjm_disc)
        exact(x) = log((1 - p) * pdf(Normal(x - 1.0, 1.0), 0.7) + p * pdf(Normal(x + 1.0, 1.0), 0.7))
        @test lp_disc(0.2) ≈ exact(0.2) rtol = 1.0e-12
        @test ForwardDiff.derivative(lp_disc, 0.2) ≈ ForwardDiff.derivative(exact, 0.2) rtol = 1.0e-12
    end

    # 3. Two free inputs (`ExpectationProductPointSet`): exact match with EA.tilted_mean_cov
    f_two(; out, a, b, c) = logpdf(Normal(a + b + c, 1.0), out)
    d_b2, d_c2 = NormalMeanVariance(0.3, 1.5), NormalMeanVariance(-0.2, 0.8)
    tjm_two = TiltedJointMessage(
        f_two, nothing,
        (PointMass(1.2), nothing, d_b2, d_c2),
        (:out, :a, :b, :c), 2, EA.EADefault(8),
    )
    lp_two = log_density_function(tjm_two)
    ref_two(x) = first(EA.tilted_mean_cov(EA.EADefault(8), bc -> f_two(out = 1.2, a = x, b = bc[1], c = bc[2]), FactorizedJoint((d_b2, d_c2))))
    @test lp_two(0.4) ≈ ref_two(0.4) rtol = 1.0e-12
    @test ForwardDiff.derivative(lp_two, 0.4) ≈ ForwardDiff.derivative(ref_two, 0.4) rtol = 1.0e-12
    eval_alloc(lp_two, 0.4)
    @test eval_alloc(lp_two, 0.4) == 0

    # 4. Deterministic node pullback (`outbound !== nothing`)
    out_msg = NormalMeanVariance(2.0, 1.0)
    d_det = NormalMeanVariance(0.5, 1.5)
    tjm_det = TiltedJointMessage((a, b) -> a + b, out_msg, (nothing, d_det), nothing, 1, EA.EADefault())
    lp_det = log_density_function(tjm_det)
    ref_det(x) = first(EA.tilted_mean_cov(EA.EADefault(), b -> logpdf(out_msg, x + b), d_det))
    @test lp_det(0.3) ≈ ref_det(0.3) rtol = 1.0e-12
    @test ForwardDiff.derivative(lp_det, 0.3) ≈ ForwardDiff.derivative(ref_det, 0.3) rtol = 1.0e-12
    eval_alloc(lp_det, 0.3)
    @test eval_alloc(lp_det, 0.3) == 0
end

@testitem "TiltedJointMessage: a stochastic backend draws afresh at each point, and a log-normaliser that is not finite has no derivative" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff, StableRNGs
    import DeltaMessagePassingRules: TiltedJointMessage, log_density_function, natural_gradient_target
    import ExpectationApproximations as EA

    f(; out, a, b) = logpdf(Normal(a * b, 1.0), out)
    message(f, backend) = TiltedJointMessage(f, nothing, (PointMass(1.5), nothing, NormalMeanVariance(0.4, 2.0)), (:out, :a, :b), 2, backend)
    lp_mc = log_density_function(message(f, EA.MonteCarlo(200, StableRNG(1))))
    @test lp_mc(0.3) != lp_mc(0.3)
    lp_gh = log_density_function(message(f, EA.GaussHermite(16)))
    @test lp_gh(0.3) == lp_gh(0.3)

    # The error of the inner draws then averages out over the outer points of a target, as it
    # does when each point has an expectation of its own; shared draws make it about 5 times larger
    q = NormalMeanVariance(0.2, 1.5)
    exact = natural_gradient_target(message(f, EA.GaussHermite(64)), q, nothing)
    errors = map(1:50) do seed
        t = natural_gradient_target(message(f, EA.MonteCarlo(200, StableRNG(seed))), q, nothing)
        return sqrt(sum(abs2, t .- exact) / sum(abs2, exact))
    end
    @test sum(errors) / length(errors) < 0.1

    # `-Inf` at every point, or `NaN` at one: the value is not finite, and its derivative is `NaN`
    never(; out, a, b) = a - Inf
    lp_never = log_density_function(message(never, EA.GaussHermite(16)))
    @test lp_never(0.3) == -Inf
    @test isnan(ForwardDiff.derivative(lp_never, 0.3))
    undefined(; out, a, b) = b > 1 ? a * NaN : f(; out, a, b)
    lp_undefined = log_density_function(message(undefined, EA.GaussHermite(16)))
    @test isnan(lp_undefined(0.3))
    @test isnan(ForwardDiff.derivative(lp_undefined, 0.3))
end

@testitem "NaturalGradientForm(belief_propagation = :all): BP over Gamma, Beta, and EF messages" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, Target, call_fallback, unwrap_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, NaturalGradientForm, TiltedJointMessage, same_density, joint_inputs_message
    import ExpectationApproximations as EA

    @test_throws ArgumentError NaturalGradientForm(belief_propagation = :invalid)
    @test sprint(show, NaturalGradientForm()) == "NaturalGradientForm(alpha = 0.5, beta = 0.2, max_step = Inf, tol = 1.0e-8)"
    @test sprint(show, NaturalGradientForm(belief_propagation = :all)) ==
        "NaturalGradientForm(alpha = 0.5, beta = 0.2, max_step = Inf, tol = 1.0e-8, belief_propagation = :all)"

    struct TestBPNormalPrec{M, T} <: ContinuousUnivariateDistribution
        μ::M
        τ::T
    end
    BayesBase.logpdf(d::TestBPNormalPrec, y) = (log(d.τ) - log(2π) - d.τ * (y - d.μ)^2) / 2
    BayesBase.insupport(::TestBPNormalPrec, y) = true
    @define_factor_node(node = TestBPNormalPrec, type = Stochastic, interfaces = [:out, :μ, :τ])

    ctx = RuleContext(expectation = EA.EADefault())
    α, β, y = 3.0, 2.0, 1.5
    args_gamma = RuleArgs(m = (out = PointMass(y), τ = GammaShapeRate(α, β)))

    # Default keeps expected log-density; `:all` sends BP TiltedJointMessage matching exact Student-t
    m_default, _ = unwrap_fallback(call_fallback(ExpectationRuleFallback(NaturalGradientForm()), TestBPNormalPrec, Target(:μ), nothing, ctx, args_gamma))
    m_bp, _ = unwrap_fallback(call_fallback(ExpectationRuleFallback(NaturalGradientForm(belief_propagation = :all)), TestBPNormalPrec, Target(:μ), nothing, ctx, args_gamma))
    @test !(m_default isa TiltedJointMessage)
    @test m_bp isa TiltedJointMessage
    student_t = y + sqrt(β / α) * TDist(2α)
    for x in (-0.5, 1.0, 2.5)
        @test logpdf(m_bp, x) ≈ logpdf(student_t, x) rtol = 1.0e-10
    end

    # Improper Gamma cavity forms a TiltedJointMessage and integrates in Positive() via Laplace
    args_improper = RuleArgs(m = (out = PointMass(y), τ = GammaShapeRate(2.0, -0.1)))
    m_imp, _ = unwrap_fallback(call_fallback(ExpectationRuleFallback(NaturalGradientForm(belief_propagation = :all)), TestBPNormalPrec, Target(:μ), nothing, ctx, args_improper))
    @test m_imp isa TiltedJointMessage
    @test isfinite(logpdf(m_imp, 0.5))

    # Explicit mean-field marginal in args.q still disables BP even under `:all`
    args_mf = RuleArgs(m = (out = PointMass(y),), q = (τ = GammaShapeRate(α, β),))
    m_mf, _ = unwrap_fallback(call_fallback(ExpectationRuleFallback(NaturalGradientForm(belief_propagation = :all)), TestBPNormalPrec, Target(:μ), nothing, ctx, args_mf))
    @test !(m_mf isa TiltedJointMessage)

    # ExponentialFamilyDistribution (e.g. Beta site) integrates cleanly via expectation_density
    struct TestBPBernoulli{P} <: DiscreteUnivariateDistribution
        p::P
    end
    BayesBase.logpdf(d::TestBPBernoulli, y) = y == 1 ? log(d.p) : log1p(-d.p)
    BayesBase.insupport(::TestBPBernoulli, y) = y == 0 || y == 1
    @define_factor_node(node = TestBPBernoulli, type = Stochastic, interfaces = [:out, :p])
    ef_beta = convert(ExponentialFamilyDistribution, Beta(2.0, 3.0))
    m_ef, _ = unwrap_fallback(
        call_fallback(
            ExpectationRuleFallback(NaturalGradientForm(belief_propagation = :all)),
            TestBPBernoulli, Target(:out), nothing, ctx, RuleArgs(m = (p = ef_beta,)),
        )
    )
    # finite_discrete_outbound collapses the BP message towards `:out` into DiscreteNonParametric
    @test logpdf(m_ef, 1) ≈ log(2.0 / 5.0) rtol = 1.0e-10
    @test logpdf(m_ef, 0) ≈ log(3.0 / 5.0) rtol = 1.0e-10

    # same_density for Gamma and ExponentialFamilyDistribution
    @test same_density(GammaShapeRate(2.0, 3.0), Gamma(2.0, 1 / 3), 1.0e-12)
    @test !same_density(GammaShapeRate(2.0, 3.0), GammaShapeRate(2.1, 3.0), 1.0e-6)
    @test same_density(ef_beta, convert(ExponentialFamilyDistribution, Beta(2.0, 3.0)), 1.0e-12)

    # Improper NormalMeanVariance (e.g. from `+` rule on an improper Gaussian site) is detected
    # by is_proper_message and routed through the Laplace path without throwing DomainError
    imp_gauss = NormalMeanVariance(1.0, -5.0)
    @test !DeltaMessagePassingRules.is_proper_message(imp_gauss)
    @test isfinite(DeltaMessagePassingRules.message_logdensity(imp_gauss, 0.5))
    args_imp_g = RuleArgs(m = (out = PointMass(y), μ = imp_gauss))
    m_imp_g, _ = unwrap_fallback(
        call_fallback(
            ExpectationRuleFallback(NaturalGradientForm(belief_propagation = :all)),
            TestBPNormalPrec, Target(:τ), nothing, ctx, args_imp_g,
        )
    )
    @test m_imp_g isa TiltedJointMessage
    @test isfinite(logpdf(m_imp_g, 2.0))
end
