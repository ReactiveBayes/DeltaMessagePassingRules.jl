# Natural-gradient propagation: `natural_gradient_target`, `G(q)⁻¹ Cov_q[T, ℓ]`, against closed
# forms in a Gaussian and a Gamma family, and `site(::NaturalGradientForm, …)`, the damped step
# towards it, in the family of the cavity.

@testmodule NaturalGradientClosedForms begin
    using BayesBase, Distributions, SpecialFunctions

    # The target at N(m, v) of `ℓ(z) = (a - 1) z - b eᶻ`, a Gamma(a, b) message pulled back
    # through `λ = eᶻ`: with ρ = E[eᶻ], Λ⋆ = bρ and ξ⋆ = (a - 1) - bρ + bρ m
    function reference_gaussian_target_of_gamma(a, b, q)
        m, v = mean_var(q)
        Λ = b * exp(m + v / 2)
        return ((a - 1) - Λ + Λ * m, Λ)
    end

    # The target at Gamma(a, b) of `ℓ(λ) = log LogNormal(λ | m, v)`, a normal message pushed
    # through `λ = eᶻ`, as its shape and rate
    function reference_gamma_target_of_lognormal(m, v, q)
        a, b = shape(q), rate(q)
        μ₁ = digamma(a) - log(b)
        κ = polygamma(2, a) / (2 * v * (a * trigamma(a) - 1))
        return ((m - μ₁) / v - a * κ, -b * κ)
    end

    export reference_gaussian_target_of_gamma, reference_gamma_target_of_lognormal
end

@testitem "natural_gradient_target: Gaussian beliefs, by Stein's lemma" tags = [:universal] setup = [NaturalGradientClosedForms] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, LinearAlgebra
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: natural_gradient_target
    import ExpectationApproximations as EA

    # one dimension, against the closed form, in ExponentialFamily's natural parameters (ξ, -Λ/2)
    for (a, b, m, v) in ((4.0, 1.0, 0.0, 1.0), (2.0, 3.0, 0.5, 0.5), (1.0, 0.5, -1.0, 0.1), (13.0, 2.0, 1.0, 2.0))
        q = NormalMeanVariance(m, v)
        η = natural_gradient_target(NodeFunctionLogPdf(z -> (a - 1) * z - b * exp(z)), q, nothing)
        ξ, Λ = reference_gaussian_target_of_gamma(a, b, q)
        @test η ≈ [ξ, -Λ / 2] rtol = 1.0e-10
        @test η ≈ getnaturalparameters(convert(ExponentialFamilyDistribution, NormalWeightedMeanPrecision(ξ, Λ))) rtol = 1.0e-10
    end
    # a logistic likelihood under broad beliefs, which bends at zero on a scale far below the
    # belief's: against a fine Riemann sum of its derivatives, ℓ' = σ(-x) and ℓ'' = -σ(x)σ(-x)
    σ(x) = inv(1 + exp(-x))
    for (m, v) in ((0.0, 100.0), (0.0, 400.0), (3.0, 20.0))
        q = NormalMeanVariance(m, v)
        grid = range(m - 40sqrt(v), m + 40sqrt(v); length = 400_001)
        weights = pdf.(Normal(m, sqrt(v)), grid) .* step(grid)
        Λ = sum(weights .* σ.(grid) .* σ.(-grid))
        ξ = sum(weights .* σ.(-grid)) + Λ * m
        @test natural_gradient_target(NodeFunctionLogPdf(x -> -log1p(exp(-x))), q, nothing) ≈ [ξ, -Λ / 2] rtol = 1.0e-8
    end

    # two dimensions: `ℓ(x) = aᵀx - exp(bᵀx)`, with ρ = E[exp(bᵀx)], E[∇ℓ] = a - ρb and
    # E[∇²ℓ] = -ρbbᵀ, so Λ⋆ = ρbbᵀ, singular, and ξ⋆ = a - ρb + Λ⋆m
    a, b = [2.0, -1.0], [0.4, 0.3]
    q = MvNormalMeanCovariance([0.3, -0.2], [1.0 0.3; 0.3 0.5])
    m, Σ = mean_cov(q)
    ρ = exp(dot(b, m) + dot(b, Σ * b) / 2)
    Λ = ρ * b * b'
    η = natural_gradient_target(NodeFunctionLogPdf(x -> dot(a, x) - exp(dot(b, x))), q, nothing)
    @test η ≈ vcat(a - ρ * b + Λ * m, vec(-Λ / 2)) atol = 1.0e-10
    # in the layout of ExponentialFamily's natural parameters of the belief's family
    @test length(η) == length(getnaturalparameters(convert(ExponentialFamilyDistribution, q)))
    # a quadratic log-density is its own target, whatever the belief, with any backend exact to
    # degree 4, as Stein's lemma for the Hessian takes the fourth moments
    A, c = [1.0 0.5; -0.2 2.0], [0.4, -1.0]
    S = (A + A') / 2
    quadratic = NodeFunctionLogPdf(x -> -dot(x - c, A * (x - c)) / 2)
    for backend in (nothing, EA.GaussHermite(3))
        @test natural_gradient_target(quadratic, q, backend) ≈ vcat(S * c, vec(-S / 2)) atol = 1.0e-10
    end
end

@testitem "natural_gradient_target: any other family, against closed forms" tags = [:universal] setup = [NaturalGradientClosedForms] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: natural_gradient_target, PushforwardMessage, family_target, log_density_function, site, NaturalGradientForm
    import ExpectationApproximations as EA

    # A Gamma belief and a log-normal message, as a distribution and as the pushforward of a
    # normal through exp: the quadrature against the closed form, in natural parameters
    # (a⋆ - 1, -b⋆), to 1e-9, small shapes included, where Gauss–Laguerre points are 10% off. By
    # `family_target` directly, so that the quadrature is tested even where ClosedFormExpectations,
    # loaded by another test item, gives a distribution's target in closed form.
    quadrature(message, q) = family_target(log_density_function(message), q, nothing)
    for (m, v, a, b) in ((0.0, 1.0, 2.0, 1.0), (1.5, 0.3, 5.0, 2.0), (-1.0, 2.0, 1.5, 0.5), (2.0, 0.05, 30.0, 3.0), (0.3, 4.0, 0.7, 1.2))
        q = GammaShapeRate(a, b)
        as, bs = reference_gamma_target_of_lognormal(m, v, q)
        for message in (LogNormal(m, sqrt(v)), PushforwardMessage(exp, (NormalMeanVariance(m, v),)))
            @test quadrature(message, q) ≈ [as - 1, -bs] rtol = 1.0e-9
            @test natural_gradient_target(message, q, nothing) ≈ [as - 1, -bs] rtol = 1.0e-9
        end
        # the parametrisation of the belief does not matter
        @test quadrature(LogNormal(m, sqrt(v)), Gamma(a, 1 / b)) ≈ [as - 1, -bs] rtol = 1.0e-9
    end
    # a given backend is used as it is: Gauss–Laguerre, whose error in `E[log λ]` falls as a power of
    # its points, set by the shape, is close at a large shape and far at a small one
    rate_only = NodeFunctionLogPdf(λ -> -2λ)
    @test natural_gradient_target(rate_only, GammaShapeRate(30.0, 2.0), EA.GaussLaguerre(64)) ≈ [0.0, -2.0] atol = 1.0e-8
    @test !isapprox(natural_gradient_target(rate_only, GammaShapeRate(0.7, 2.0), EA.GaussLaguerre(16)), [0.0, -2.0]; atol = 1.0e-3)
    @test natural_gradient_target(rate_only, GammaShapeRate(0.7, 2.0), nothing) ≈ [0.0, -2.0] atol = 1.0e-9
    # a log-density of the belief's family is its own target: a Beta's (a - 1, b - 1)
    @test natural_gradient_target(NodeFunctionLogPdf(x -> 3log(x) + 2log(1 - x)), Beta(2.0, 5.0), nothing) ≈ [3.0, 2.0] rtol = 1.0e-6
    # also with a parameter below one, whose upper quantiles round to 1 in floating point, where the
    # points used to be NaN and the site stayed flat
    for belief in (Beta(2.0, 0.5), Beta(0.5, 0.5), Beta(0.3, 2.0))
        @test natural_gradient_target(NodeFunctionLogPdf(x -> 3log(x) + 2log(1 - x)), belief, nothing) ≈ [3.0, 2.0] rtol = 1.0e-5
        step = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), NodeFunctionLogPdf(x -> 2log(x)), belief)
        @test step.outcome.method === :natural_gradient
        @test step.outcome.η ≈ [2.0, 0.0] atol = 1.0e-6
    end
    # and Gamma beliefs of small shapes, a rate's target in natural parameters (0, -2)
    for a in (0.05, 0.1, 0.3)
        @test natural_gradient_target(rate_only, GammaShapeRate(a, 2.0), nothing) ≈ [0.0, -2.0] atol = 1.0e-8
    end
    # where the message's log-density underflows on a negligible mass, those points are left out:
    # tanh(x) is 1 in floating point beyond 19
    beta_of_tanh = NodeFunctionLogPdf(x -> 6log(tanh(x)) + 2log(1 - tanh(x)))
    @test all(isfinite, natural_gradient_target(beta_of_tanh, GammaShapeRate(1.0, 1.0), nothing))
    # not where it holds mass
    @test !all(isfinite, natural_gradient_target(NodeFunctionLogPdf(x -> x < 1 ? 0.0 : -Inf), GammaShapeRate(1.0, 1.0), nothing))
end

@testitem "PushforwardMessage: its log-density" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    import DeltaMessagePassingRules: PushforwardMessage

    # through a monotone function of one input, the density of the pushforward
    lognormal = PushforwardMessage(exp, (NormalMeanVariance(0.3, 0.5),))
    for z in (0.1, 1.0, 4.0)
        @test logpdf(lognormal, z) ≈ logpdf(LogNormal(0.3, sqrt(0.5)), z) rtol = 1.0e-10
    end
    @test logpdf(lognormal, -1.0) == -Inf
    # decreasing, of an input on the positive half-line, and saturating: 1/x and tanh of a Gamma
    @test logpdf(PushforwardMessage(x -> 1 / x, (Gamma(3.0, 0.5),)), 0.8) ≈ logpdf(InverseGamma(3.0, 2.0), 0.8) rtol = 1.0e-10
    for y in (0.1, 0.5, 0.999)
        @test logpdf(PushforwardMessage(tanh, (GammaShapeRate(1.0, 1.0),)), y) ≈ -atanh(y) - log(1 - y^2) rtol = 1.0e-8
    end
    # with a constant among the inputs, folded in
    shifted = PushforwardMessage((x, c) -> x + c, (NormalMeanVariance(0.0, 1.0), PointMass(2.0)))
    @test logpdf(shifted, 1.5) ≈ logpdf(Normal(2.0, 1.0), 1.5) rtol = 1.0e-10
    # not monotone, or of two inputs: the moment-matched Gaussian, exact for a linear function
    square = PushforwardMessage(x -> x^2, (NormalMeanVariance(0.0, 1.0),))
    @test logpdf(square, 1.0) ≈ logpdf(Normal(1.0, sqrt(2.0)), 1.0) rtol = 1.0e-8
    sum_of_two = PushforwardMessage(+, (NormalMeanVariance(1.0, 1.0), NormalMeanVariance(2.0, 3.0)))
    @test logpdf(sum_of_two, 2.5) ≈ logpdf(Normal(3.0, 2.0), 2.5) rtol = 1.0e-8
    @test insupport(sum_of_two, 2.5)
end

@testitem "PushforwardMessage: the density prepared once, through a known inverse" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, ForwardDiff
    import DeltaMessagePassingRules: PushforwardMessage, same_message
    using LogExpFunctions: logistic, logit

    # `exp` and `logistic` are inverted by `log` and `logit`: the log-normal and logit-normal
    # densities, also with derivatives, which the projections take
    lognormal = PushforwardMessage(exp, (NormalMeanVariance(0.3, 0.5),))
    logitnormal(z) = logpdf(Normal(0.3, sqrt(0.5)), logit(z)) - log(z * (1 - z))
    logistic_normal = PushforwardMessage(logistic, (NormalMeanVariance(0.3, 0.5),))
    for z in (0.05, 0.5, 0.95)
        @test logpdf(logistic_normal, z) ≈ logitnormal(z) rtol = 1.0e-12
        @test ForwardDiff.derivative(z -> logpdf(logistic_normal, z), z) ≈ ForwardDiff.derivative(logitnormal, z) rtol = 1.0e-10
    end
    for z in (0.1, 1.0, 4.0)
        @test ForwardDiff.derivative(z -> logpdf(lognormal, z), z) ≈ ForwardDiff.derivative(z -> logpdf(LogNormal(0.3, sqrt(0.5)), z), z) rtol = 1.0e-10
    end
    # outside the range of the function, or where its inverse is not finite
    @test logpdf(lognormal, 0.0) == -Inf && logpdf(logistic_normal, 1.5) == -Inf && logpdf(logistic_normal, 1.0) == -Inf
    # `sqrt` of an input on the positive half-line: its inverse squares any number, and a negative
    # one is outside the range of `sqrt`
    root = PushforwardMessage(sqrt, (GammaShapeRate(2.0, 1.0),))
    @test logpdf(root, -0.5) == -Inf
    @test logpdf(root, 0.5) ≈ logpdf(Gamma(2.0, 1.0), 0.25) + log(2 * 0.5) rtol = 1.0e-12

    # prepared once: an evaluation only evaluates the prepared density
    logpdf(lognormal, 1.0)
    allocations(message, z) = @allocated logpdf(message, z)
    allocations(lognormal, 1.0)
    @test allocations(lognormal, 1.0) == 0
    # and compared by its function and inputs, as before
    @test same_message(lognormal, PushforwardMessage(exp, (NormalMeanVariance(0.3, 0.5),)))

    # a density that cannot be prepared fails where it is evaluated, not where the message is made
    struct Unsupported <: ContinuousUnivariateDistribution end
    DeltaMessagePassingRules.is_proper_message(::Unsupported) = true
    failing = PushforwardMessage(+, (Unsupported(), NormalMeanVariance(0.0, 1.0)))
    @test_throws Exception logpdf(failing, 0.0)

    # the image of a domain, unknown where the function fails or is not a number at its ends, and
    # an inverse that is not defined at a point, outside an unknown range
    @test DeltaMessagePassingRules.image(exp, (-Inf, Inf)) == (0.0, Inf)
    @test isnothing(DeltaMessagePassingRules.image(exp, nothing))
    @test isnothing(DeltaMessagePassingRules.image(x -> throw(DomainError(x)), (0.0, 1.0)))
    @test isnothing(DeltaMessagePassingRules.image(x -> NaN, (0.0, 1.0)))
    @test DeltaMessagePassingRules.inverse_log_density(Normal(), exp, log, nothing, nothing)(-1.0) == -Inf
    @test DeltaMessagePassingRules.inverse_log_density(Normal(), exp, z -> Inf, nothing, nothing)(1.0) == -Inf
end

@testitem "site: NaturalGradientForm, its cases" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: NaturalGradientForm, site, natural_gradient_target, TiltedJointMessage, PushforwardMessage
    import ExpectationApproximations as EA

    form = NaturalGradientForm()
    raw = NodeFunctionLogPdf(x -> 2x - exp(x))
    # a raw message passes while there is no cavity; a closed one is its own site
    passed = site(form, raw, missing)
    @test passed.site === raw && passed.outcome == (method = :waiting,)
    @test site(form, PushforwardMessage(exp, (NormalMeanVariance(0.0, 1.0),)), missing).outcome.method === :waiting
    gaussian = NormalMeanVariance(1.0, 2.0)
    @test site(form, gaussian, missing).site === gaussian
    @test site(form, gaussian, NormalWeightedMeanPrecision(0.1, 2.0)).site === gaussian
    @test site(form, PointMass(1.0), GammaShapeRate(2.0, 1.0)).outcome.method === :closed_form
    # a Gamma enters by shape and rate, whose products with an improper site are closed, and any
    # other family as an ExponentialFamilyDistribution
    own = site(form, Gamma(2.0, 0.5), GammaShapeRate(3.0, 1.0))
    @test own.site isa GammaShapeRate && shape(own.site) == 2.0 && rate(own.site) == 2.0 && own.outcome.method === :closed_form
    @test prod(GenericProd(), own.site, GammaShapeRate(-0.5, 0.5)) == GammaShapeRate(0.5, 2.5)
    beta = site(form, Beta(2.0, 3.0), Beta(1.0, 1.0))
    @test beta.site isa ExponentialFamilyDistribution && convert(Distribution, beta.site) == Beta(2.0, 3.0)
    # and so against a cavity in no family with sites, such as a projection onto the unit interval
    # while another edge's site has not formed: a plain Beta would not multiply with the Beta sites
    # of the other edges, and the variable's marginal would stay a projection
    unformed = site(form, Beta(2.0, 3.0), EA.TransformedGaussian(NormalMeanVariance(0.0, 1.0), EA.UnitInterval()))
    @test unformed.site isa ExponentialFamilyDistribution && convert(Distribution, unformed.site) == Beta(2.0, 3.0)
    @test unformed.outcome.method === :closed_form
    # against a cavity in no family with sites, a categorical's, the message passes; a product of
    # raw messages is replaced by its Laplace approximation, a Gaussian, and the step is taken
    @test site(form, raw, Categorical([0.5, 0.5])).outcome.method === :passed
    @test site(form, raw, ProductOf(NormalMeanVariance(0.0, 1.0), raw)).outcome.method === :natural_gradient

    # the first step starts from the flat site: alpha = 1 and beta = 0 jump to the target at the cavity
    cavity = NormalMeanVariance(0.5, 1.0)
    target = natural_gradient_target(raw, cavity, nothing)
    jump = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), raw, cavity)
    @test jump.outcome.method === :natural_gradient && jump.outcome.iterations == 1 && !jump.outcome.converged
    @test collect(weightedmean_precision(jump.site)) ≈ [target[1], -2 * target[2]]
    @test jump.outcome.η ≈ target && jump.outcome.velocity ≈ target
    # the damped step threads its state through `previous`: v ← βv + α(η⋆ - η), η ← η + v
    first = site(form, raw, cavity)
    @test first.outcome.η ≈ 0.5 * target
    q = prod(GenericProd(), cavity, first.site)
    second = site(form, raw, cavity, first.outcome)
    expected = 0.2 * first.outcome.velocity + 0.5 * (natural_gradient_target(raw, q, nothing) - first.outcome.η)
    @test second.outcome.velocity ≈ expected
    @test second.outcome.η ≈ first.outcome.η + expected && second.outcome.iterations == 2
    # repeated, it settles at the target of its own marginal, the fixed point
    state = let state = first.outcome
        for _ in 1:80
            state = site(form, raw, cavity, state).outcome
        end
        state
    end
    @test state.converged
    marginal = DeltaMessagePassingRules.family_marginal(NormalMeanVariance, [0.5, -0.5] + state.η, nothing)
    @test natural_gradient_target(raw, marginal, nothing) ≈ state.η rtol = 1.0e-8
    # a previous outcome of another family, or of another method, starts afresh
    @test site(form, raw, cavity, (method = :laplace, mode = 0.3)).outcome.iterations == 1

    # the step is clipped to max_step
    clipped = site(NaturalGradientForm(alpha = 1.0, beta = 0.0, max_step = 0.1), raw, cavity)
    @test sqrt(sum(abs2, clipped.outcome.η)) ≈ 0.1

    # halved until the marginal is proper: a message that takes 5 from a Gamma's shape
    shrinking = NodeFunctionLogPdf(x -> -5 * log(x))
    gamma_cavity = GammaShapeRate(2.0, 1.0)
    halved = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), shrinking, gamma_cavity)
    @test halved.site isa GammaShapeRate
    @test shape(prod(GenericProd(), gamma_cavity, halved.site)) > 0
    # the target is (-5, 0), the step halved twice, to (-1.25, 0), the shape at 0.75
    @test halved.outcome.η ≈ [-1.25, 0.0] atol = 1.0e-8
    # a last site that, against a cavity that has moved, gives an improper marginal is halved first
    moved = site(form, shrinking, GammaShapeRate(1.2, 1.0), halved.outcome)
    @test shape(prod(GenericProd(), GammaShapeRate(1.2, 1.0), moved.site)) > 0
    # a cavity against which no halving of the last site gives a proper marginal: the engine keeps
    # the last site, and the outcome keeps its parameters, for the next step to start from
    stuck = site(form, shrinking, GammaShapeRate(-0.5, 1.0), halved.outcome)
    @test stuck.site === nothing && stuck.outcome.η == halved.outcome.η && iszero(stuck.outcome.velocity) && !stuck.outcome.converged
    # a target that is not finite leaves the site, or sends the flat one at a first step, and says so
    nowhere = NodeFunctionLogPdf(x -> NaN)
    kept = site(form, nowhere, cavity, jump.outcome)
    @test kept.site === nothing && kept.outcome.method === :nonfinite && kept.outcome.η == jump.outcome.η
    flat = site(form, nowhere, cavity)
    @test collect(weightedmean_precision(flat.site)) == [0.0, 0.0] && !flat.outcome.converged && flat.outcome.method === :nonfinite

    # a TiltedJointMessage, belief propagation's message `log ∫ f c`: here `log N(1 | a, 3)`,
    # quadratic, so that one undamped step reaches its site
    f(; out, a, b) = logpdf(Normal(a + b, 1.0), out)
    joint = TiltedJointMessage(f, nothing, (PointMass(1.0), nothing, NormalMeanVariance(0.0, 2.0)), (:out, :a, :b), 2, EA.EADefault())
    @test site(form, joint, missing).outcome.method === :waiting
    reached = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), joint, NormalMeanVariance(0.0, 1.0))
    @test collect(weightedmean_precision(reached.site)) ≈ [1 / 3, 1 / 3] rtol = 1.0e-6
    @test site(form, joint, Categorical([0.5, 0.5])).outcome.method === :passed

    @test_throws ArgumentError NaturalGradientForm(alpha = 0.0)
    @test_throws ArgumentError NaturalGradientForm(beta = 1.0)
    @test_throws ArgumentError NaturalGradientForm(max_step = 0.0)
    @test sprint(show, NaturalGradientForm()) == "NaturalGradientForm(alpha = 0.5, beta = 0.2, max_step = Inf, tol = 1.0e-8)"
end

@testitem "natural_gradient_target: a closed form, by a method for the message" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    import DeltaMessagePassingRules: NaturalGradientForm, natural_gradient_target, site, is_closed_form

    # a raw message type of another package, with its target in closed form at a Gamma belief
    struct ShapeShift
        k::Float64
    end
    DeltaMessagePassingRules.is_closed_form(::ShapeShift) = false
    DeltaMessagePassingRules.natural_gradient_target(message::ShapeShift, q::GammaDistributionsFamily, backend) = [message.k, 0.0]
    result = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), ShapeShift(1.5), GammaShapeRate(2.0, 1.0))
    @test result.site isa GammaShapeRate && shape(result.site) == 2.5 && rate(result.site) == 0
    @test result.outcome.η == [1.5, 0.0]
end

@testitem "natural_gradient_target: in closed form with ClosedFormExpectations" tags = [:universal] setup = [NaturalGradientClosedForms] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily
    using MessagePassingRulesBase: NodeFunctionLogPdf
    using ClosedFormExpectations: LogGammaKernel, LogNormalKernel
    import DeltaMessagePassingRules: natural_gradient_target, closed_form_integrand, closed_form_target, PulledBack,
        PushforwardMessage, gaussian_target, family_target, log_density_function, site, NaturalGradientForm

    # A Poisson count `y` through a log rate: the message on the rate, Gamma(y + 1, 1), pulled
    # back through `exp`, is the kernel `LogGammaKernel(1, y)`, also for `y = 0`
    for y in (0, 1, 7), (m, v) in ((0.3, 0.5), (-1.0, 2.0))
        pulled = NodeFunctionLogPdf(PulledBack(exp, GammaShapeRate(y + 1.0, 1.0)))
        q = NormalMeanVariance(m, v)
        @test closed_form_integrand(pulled) isa LogGammaKernel
        @test closed_form_integrand(pulled)(0.4) ≈ y * 0.4 - exp(0.4)
        ξ, Λ = reference_gaussian_target_of_gamma(y + 1.0, 1.0, q)
        closed = natural_gradient_target(pulled, q, nothing)
        @test closed ≈ [ξ, -Λ / 2] rtol = 1.0e-12
        @test closed ≈ gaussian_target(log_density_function(pulled), q, nothing) rtol = 1.0e-9
    end

    # A log-normal message at a Gamma belief
    for (m, v) in ((0.5, 0.4), (-1.0, 3.0)), (a, b) in ((3.0, 2.0), (0.8, 0.5))
        message, q = LogNormal(m, sqrt(v)), GammaShapeRate(a, b)
        as, bs = reference_gamma_target_of_lognormal(m, v, q)
        ℓ = closed_form_integrand(message)
        @test ℓ == Base.Fix1(logpdf, message)
        @test closed_form_target(ℓ, q) ≈ [as - 1, -bs] rtol = 1.0e-12
        @test natural_gradient_target(message, q, nothing) == closed_form_target(ℓ, q)
        @test closed_form_target(ℓ, q) ≈ family_target(log_density_function(message), q, nothing) rtol = 1.0e-8
    end

    # A normal message (proper or improper) pushed forward through `exp` has log-density
    # `(ξ - 1) log λ - (w / 2) (log λ)²` (`LogNormalKernel(ξ, w)`), hitting the closed form at a
    # Gamma belief.
    for (m, v) in ((0.5, 0.4), (-1.0, 3.0)), (a, b) in ((3.0, 2.0), (0.8, 0.5))
        pushed = PushforwardMessage(exp, (NormalMeanVariance(m, v),))
        q = GammaShapeRate(a, b)
        @test closed_form_integrand(pushed) isa LogNormalKernel
        as, bs = reference_gamma_target_of_lognormal(m, v, q)
        closed = natural_gradient_target(pushed, q, nothing)
        @test closed ≈ [as - 1, -bs] rtol = 1.0e-12
        @test closed ≈ family_target(log_density_function(pushed), q, nothing) rtol = 1.0e-8
    end
    # Flat and improper normals pushed through `exp` hit the same closed-form `LogNormalKernel`
    q_g = GammaShapeRate(2.5, 1.5)
    for (ξ, w) in ((0.0, 0.0), (0.2, -0.5))
        imp_pushed = PushforwardMessage(exp, (NormalWeightedMeanPrecision(ξ, w),))
        @test logpdf(imp_pushed, 2.0) ≈ (ξ - 1.0) * log(2.0) - (w / 2) * log(2.0)^2
        @test logpdf(imp_pushed, -1.0) == -Inf
        ℓ = closed_form_integrand(imp_pushed)
        @test ℓ isa LogNormalKernel
        @test !isnothing(closed_form_target(ℓ, q_g))
        @test natural_gradient_target(imp_pushed, q_g, nothing) == closed_form_target(ℓ, q_g)
        @test natural_gradient_target(imp_pushed, q_g, nothing) ≈
            family_target(log_density_function(imp_pushed), q_g, nothing) rtol = 1.0e-8
    end

    # A proper Gamma message pushed forward through `log` has log-density `a z - b eᶻ`
    # (LogGammaKernel(1 / b, a)), hitting the closed form at a normal belief.
    for (a, b) in ((3.0, 2.0), (0.8, 0.5)), (m, v) in ((0.3, 0.5), (-1.0, 2.0))
        pushed = PushforwardMessage(log, (GammaShapeRate(a, b),))
        q = NormalMeanVariance(m, v)
        @test closed_form_integrand(pushed) isa LogGammaKernel
        @test closed_form_integrand(pushed)(0.4) ≈ a * 0.4 - b * exp(0.4)
        ξ, Λ = reference_gaussian_target_of_gamma(a + 1.0, b, q)
        closed = natural_gradient_target(pushed, q, nothing)
        @test closed ≈ [ξ, -Λ / 2] rtol = 1.0e-12
        @test closed ≈ gaussian_target(log_density_function(pushed), q, nothing) rtol = 1.0e-9
    end
    @test isnothing(closed_form_integrand(PushforwardMessage(log, (GammaShapeRate(-0.5, 1.0),))))

    # A Laplace message, `-|x - μ| / θ`, at a normal belief, which the quadrature handles poorly at
    # the kink: `E[ℓ'] = (2Φ((μ - m)/σ) - 1) / θ` and `E[ℓ''] = -2 q(μ) / θ`
    μ, θ, q = 0.5, 2.0, NormalMeanVariance(0.3, 0.8)
    Λ = 2 * pdf(q, μ) / θ
    ξ = (2 * cdf(Normal(mean(q), std(q)), μ) - 1) / θ + Λ * mean(q)
    @test natural_gradient_target(Laplace(μ, θ), q, nothing) ≈ [ξ, -Λ / 2] rtol = 1.0e-12

    # Without a closed form, the quadrature: a Beta message, a closure, a multivariate belief
    @test isnothing(closed_form_target(Base.Fix1(logpdf, Beta(2.0, 3.0)), NormalMeanVariance(0.3, 0.8)))
    @test isnothing(closed_form_integrand(NodeFunctionLogPdf(x -> -x^4)))
    @test natural_gradient_target(NodeFunctionLogPdf(x -> -x^4), NormalMeanVariance(0.3, 0.8), nothing) ≈
        gaussian_target(x -> -x^4, NormalMeanVariance(0.3, 0.8), nothing)
    @test isnothing(closed_form_target(Base.Fix1(logpdf, MvNormalMeanCovariance([0.0, 1.0], [1.0 0.0; 0.0 1.0])), MvNormalMeanCovariance([0.0, 0.0], [1.0 0.0; 0.0 1.0])))

    # A site's step goes to the closed form: from the flat site, an undamped step lands on the
    # target at the cavity, a Poisson count of 2's message through `exp`
    pulled = NodeFunctionLogPdf(PulledBack(exp, GammaShapeRate(3.0, 1.0)))
    cavity = NormalMeanVariance(0.2, 0.6)
    jump = site(NaturalGradientForm(alpha = 1.0, beta = 0.0), pulled, cavity)
    ξ, Λ = reference_gaussian_target_of_gamma(3.0, 1.0, cavity)
    @test jump.outcome.method === :natural_gradient
    @test jump.outcome.η ≈ [ξ, -Λ / 2] rtol = 1.0e-12
    @test jump.site isa NormalWeightedMeanPrecision
    @test collect(weightedmean_precision(jump.site)) ≈ [ξ, Λ] rtol = 1.0e-12

    # PiecewiseLinear (LeakyReLU and 3-segment PWL spline): both pullback and pushforward hit
    # closed-form PiecewiseQuadraticKernel targets at a Gaussian belief (proper and improper)
    using ClosedFormExpectations: LeakyReLU, PiecewiseLinear, PiecewiseQuadraticKernel
    for act in (LeakyReLU(0.35, 1.0), PiecewiseLinear((-0.3, 0.3), (0.35, 0.675, 1.0)))
        for msg in (NormalMeanVariance(0.4, 0.7), NormalWeightedMeanPrecision(0.2, -0.3))
            q_pwl = NormalMeanVariance(0.25, 0.9)
            pulled_pwl = NodeFunctionLogPdf(PulledBack(act, msg))
            @test closed_form_integrand(pulled_pwl) isa PiecewiseQuadraticKernel
            t_back = natural_gradient_target(pulled_pwl, q_pwl, nothing)
            @test t_back == closed_form_target(closed_form_integrand(pulled_pwl), q_pwl)
            @test t_back ≈ gaussian_target(log_density_function(pulled_pwl), q_pwl, nothing) rtol = 1.0e-3

            pushed_pwl = PushforwardMessage(act, (msg,))
            @test closed_form_integrand(pushed_pwl) isa PiecewiseQuadraticKernel
            t_fwd = natural_gradient_target(pushed_pwl, q_pwl, nothing)
            @test t_fwd == closed_form_target(closed_form_integrand(pushed_pwl), q_pwl)
            @test all(isfinite, t_fwd)
        end
    end
    # Non-monotone PiecewiseLinear falls back cleanly on pushforward (no closed-form pushforward)
    nonmono_pwl = PiecewiseLinear((0.0,), (-1.0, 1.0))
    pushed_nonmono = PushforwardMessage(nonmono_pwl, (NormalMeanVariance(0.2, 0.8),))
    @test isnothing(closed_form_integrand(pushed_nonmono))
    @test all(isfinite, natural_gradient_target(pushed_nonmono, NormalMeanVariance(0.5, 0.6), nothing))
    # Custom-density PushforwardMessage on a monotone PiecewiseLinear still resolves closed form
    custom_pushed = PushforwardMessage(LeakyReLU(0.35, 1.0), (NormalMeanVariance(0.4, 0.7),), nothing, x -> 0.0)
    @test closed_form_integrand(custom_pushed) isa PiecewiseQuadraticKernel
end

@testitem "ExpectationRuleFallback: the free-energy term of each site form" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, MessagePassingRulesBase
    using MessagePassingRulesBase: RuleArgs, RuleContext, unwrap_outcome, call_energy_fallback
    import DeltaMessagePassingRules: ExpectationRuleFallback, LaplaceForm, MomentForm, NaturalGradientForm, cavity_energy
    import ExpectationApproximations as EA

    struct Observation{X}
        x::X
    end
    BayesBase.logpdf(d::Observation, y) = -(y - d.x)^2 / (2 * 0.5) - log(2π * 0.5) / 2
    @define_factor_node(node = Observation, type = Stochastic, interfaces = [:out, :x])

    @test ExpectationRuleFallback().energy === :average
    @test ExpectationRuleFallback(LaplaceForm()).energy === :cavity
    @test ExpectationRuleFallback(MomentForm()).energy === :cavity
    @test ExpectationRuleFallback(NaturalGradientForm()).energy === :average
    @test ExpectationRuleFallback(LaplaceForm(); energy = :average).energy === :average
    @test_throws ArgumentError ExpectationRuleFallback(LaplaceForm(); energy = :bethe)

    y, q = 1.2, NormalMeanVariance(0.4, 0.3)
    ctx = RuleContext(expectation = EA.EADefault())
    marginals = (out = PointMass(y), x = q)
    args = RuleArgs(m = (out = PointMass(y), x = NormalMeanVariance(0.3, 2.0)), q = marginals)
    # the average energy -E_q[log f], given the inbound messages or not
    average = -(-((y - mean(q))^2 + var(q)) / (2 * 0.5) - log(2π * 0.5) / 2)
    @test call_energy_fallback(ExpectationRuleFallback(NaturalGradientForm()), Observation, nothing, ctx, args) ≈ average
    @test call_energy_fallback(ExpectationRuleFallback(), Observation, nothing, ctx, RuleArgs(q = marginals)) ≈ average
    # expectation propagation's term under the other forms
    @test first(unwrap_outcome(call_energy_fallback(ExpectationRuleFallback(LaplaceForm()), Observation, nothing, ctx, args))) ≈
        first(unwrap_outcome(cavity_energy(LaplaceForm(), Observation, ctx, args)))
end

@testitem "site: Gaussian messages in their cavity's family need no parameter packing" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, ExponentialFamily, LinearAlgebra
    import DeltaMessagePassingRules: NaturalGradientForm, site

    form = NaturalGradientForm()
    message = MvNormalWeightedMeanPrecision(ones(13), Matrix{Float64}(I, 13, 13))
    for precision in (1.0, 0.0, -1.0)
        cavity = MvNormalWeightedMeanPrecision(zeros(13), precision * Matrix{Float64}(I, 13, 13))
        result = site(form, message, cavity)
        @test result.site === message && result.outcome.method === :closed_form
    end
    cavity = MvNormalMeanCovariance(zeros(13), Matrix{Float64}(I, 13, 13))
    allocations(message, cavity) = @allocated site(form, message, cavity)
    allocations(message, cavity)
    @test allocations(message, cavity) == 0
end

@testitem "NaturalGradientForm: a univariate site steps in static parameters, as the vector computation does" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, StaticArrays
    using MessagePassingRulesBase: NodeFunctionLogPdf
    import DeltaMessagePassingRules: NaturalGradientForm, site, gaussian_target, target_covariances, prepare_target, family_parameters, PulledBack
    import ExpectationApproximations as EA

    # Stein's lemma in one pass, against the covariances of the vector computation, where `ℓ` is
    # smooth, not finite in a tail, or not finite near the mean
    ℓ_smooth(x) = 2.0 * x - exp(0.5 * x) - 0.1 * x^2
    ℓ_tail(x) = x > 6.0 ? -Inf : -0.5 * (x - 0.3)^2
    ℓ_hole(x) = abs(x) < 1.0 ? -Inf : -x^2
    q = NormalWeightedMeanPrecision(0.4, 1.8)
    m, v = mean_var(q)
    for ℓ in (ℓ_smooth, ℓ_tail, ℓ_hole), backend in (EA.GaussHermite(9), EA.EADefault(9), nothing)
        target = gaussian_target(ℓ, q, backend)
        c = target_covariances(ℓ, x -> [x - m, (x - m)^2], m, prepare_target(backend, q))
        Λ = -c[2] / v^2
        expected = [c[1] / v + Λ * m, -Λ / 2]
        @test target isa SVector{2}
        if all(isnan, expected)
            @test all(isnan, target)
        else
            @test collect(target) ≈ expected rtol = 1.0e-12
        end
    end
    @test family_parameters(q)[2] isa SVector{2}
    @test family_parameters(Gamma(2.0, 0.5))[2] isa SVector{2}

    # a step and the next allocate little more than the outcome: about 200 bytes, by the Julia
    # version, where parameters in vectors took about 8 kB
    form = NaturalGradientForm(alpha = 0.5, beta = 0.2, backend = EA.GaussHermite(9))
    message = NodeFunctionLogPdf(PulledBack(x -> 0.675 * x + 0.325 * sqrt(x * x + 0.09), NormalWeightedMeanPrecision(-0.2, 2.0)))
    cavity = NormalWeightedMeanPrecision(0.3, 1.5)
    first_step = site(form, message, cavity)
    @test first_step.outcome.η isa SVector{2}
    second_step = site(form, message, cavity, first_step.outcome)
    @test second_step.outcome.iterations == 2
    # an outcome that kept its parameters in a vector, from an earlier version, still continues
    vector_outcome = merge(first_step.outcome, (; η = collect(first_step.outcome.η), velocity = collect(first_step.outcome.velocity)))
    @test site(form, message, cavity, vector_outcome).outcome.η ≈ second_step.outcome.η
    steps(form, message, cavity, previous) = @allocated site(form, message, cavity, previous)
    steps(form, message, cavity, first_step.outcome)
    @test steps(form, message, cavity, first_step.outcome) <= 1024
end

@testitem "NaturalGradientForm: Gamma family_target and cavity_step in static parameters" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, StaticArrays
    import DeltaMessagePassingRules: NaturalGradientForm, site, family_target, target_covariances, prepare_target, flat_statistics, TiltedJointMessage
    import ExpectationApproximations as EA

    ℓ_smooth(x) = 0.5 * log(x) - 0.5 * x * 12.5 - 0.05 * x^2
    ℓ_tail(x) = x > 100.0 ? -Inf : 0.5 * log(x) - 2.0 * x
    ℓ_hole(x) = x < 5.0 ? -Inf : -x
    for (q, rtol) in ((Gamma(2.0, 0.5), 1.0e-12), (GammaShapeRate(25.0, 250_000.0), 1.0e-8))
        ef = convert(ExponentialFamilyDistribution, q)
        statistics = x -> flat_statistics(sufficientstatistics(ef, x))
        for ℓ in (ℓ_smooth, ℓ_tail, ℓ_hole), backend in (EA.UnconstrainedLegendre(6), EA.EADefault(), nothing)
            target = family_target(ℓ, q, backend)
            expected = fisherinformation(ef) \ target_covariances(ℓ, statistics, mean(q), prepare_target(backend, q))
            @test target isa SVector{2}
            if all(isnan, expected)
                @test all(isnan, target)
            else
                @test collect(target) ≈ expected rtol = rtol
            end
        end
    end

    # Gamma site update with a TiltedJointMessage keeps static parameters across iterations
    f(; out, z, γ) = logpdf(Normal((z - 80.0)^2, 1.0 / sqrt(γ)), out)
    tjm = TiltedJointMessage(f, nothing, (PointMass(3600.0), NormalMeanVariance(20.0, 4.0), nothing), (:out, :z, :γ), 3, EA.EADefault())
    cavity = GammaShapeRate(25.0, 250_000.0)
    form = NaturalGradientForm(alpha = 0.5, beta = 0.2)
    step1 = site(form, tjm, cavity)
    @test step1.site isa GammaShapeRate
    @test step1.outcome.η isa SVector{2}
    step2 = site(form, tjm, cavity, step1.outcome)
    @test step2.outcome.η isa SVector{2}
    @test step2.outcome.iterations == 2
end

@testitem "NaturalGradientForm: Gamma targets against exact and reference targets, with any backend" tags = [:universal] begin
    using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, LogExpFunctions
    import DeltaMessagePassingRules: natural_gradient_target, NodeFunctionLogPdf
    import ExpectationApproximations as EA

    # `ℓ = k log x - x` is linear in the sufficient statistics `(log x, x)`, so that its target is
    # `(k, -1)` at any Gamma belief
    poisson = NodeFunctionLogPdf(x -> 7 * log(x) - x)
    for q in (GammaShapeRate(0.3, 2.0), GammaShapeRate(2.0, 1.0), GammaShapeRate(25.0, 250_000.0), Gamma(100.0, 0.01)),
            backend in (nothing, EA.DoubleExponential(), EA.UnconstrainedLegendre(), EA.EADefault())
        @test natural_gradient_target(poisson, q, backend) ≈ [7.0, -1.0] rtol = 1.0e-7
    end

    # A steep sigmoid, which 48 points do not resolve: the default rule adds points, and so does an
    # explicit `DoubleExponential`, whose direct expectation is used rather than a prepared set
    q = GammaShapeRate(5.0, 1.0)
    sharp = NodeFunctionLogPdf(x -> log(logistic(30 * (x - 5.8) / sqrt(5.0))))
    reference = natural_gradient_target(sharp, q, EA.DoubleExponential(4001; refinements = 0))
    default = natural_gradient_target(sharp, q, nothing)
    @test natural_gradient_target(sharp, q, EA.DoubleExponential()) == default
    @test default ≈ reference rtol = 1.0e-5
    @test !isapprox(natural_gradient_target(sharp, q, EA.DoubleExponential(48; refinements = 0)), reference; rtol = 1.0e-5)
end
