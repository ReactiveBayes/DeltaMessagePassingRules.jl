@testitem "DetLinear: node specification, forward and backward rules" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, Distributions, LinearAlgebra, StableRNGs

    # Node function and specification
    @test DetLinear([1.0, -2.0], 0.5, [2.0, 1.0]) == 0.5
    @test MessagePassingRulesBase.sdtype(DetLinear) isa Deterministic
    @test Tuple(MessagePassingRulesBase.interfaces(DetLinear)) == (:out, :w, :b, :in)

    q_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.05; 0.05 0.5])
    q_b = NormalMeanVariance(0.5, 0.1)
    m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 -0.04; -0.04 0.4])
    μw, Σw = mean_cov(q_w)
    μb, vb = mean_var(q_b)
    μh, Σh = mean_cov(m_in)

    # Forward (:out): exact first and second moments, verified analytically and by Monte Carlo
    fwd = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :out,
            q = (w = q_w, b = q_b), m = (in = m_in,),
        )
    )
    @test fwd isa NormalMeanVariance
    expected_m = dot(μw, μh) + μb
    expected_v = dot(μw, Σh, μw) + dot(μh, Σw, μh) + tr(Σw * Σh) + vb
    @test mean(fwd) ≈ expected_m
    @test var(fwd) ≈ expected_v

    rng = StableRNG(42)
    N = 100_000
    ws = rand(rng, MvNormal(μw, Σw), N)
    hs = rand(rng, MvNormal(μh, Σh), N)
    bs = rand(rng, Normal(μb, sqrt(vb)), N)
    ys = [dot(@view(ws[:, i]), @view(hs[:, i])) + bs[i] for i in 1:N]
    @test mean(ys) ≈ mean(fwd) atol = 0.03
    @test var(ys) ≈ var(fwd) rtol = 0.02

    # Forward (:out) with observed PointMass input
    x_obs = [2.0, 1.0]
    fwd_pm = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :out,
            q = (w = q_w, b = q_b), m = (in = PointMass(x_obs),),
        )
    )
    @test mean(fwd_pm) ≈ dot(μw, x_obs) + μb
    @test var(fwd_pm) ≈ dot(x_obs, Σw, x_obs) + vb

    # Backward (:in, :w, :b)
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)
    ξ, κ = weightedmean_precision(m_out)

    bwd_in = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :in,
            m = (out = m_out,), q = (w = q_w, b = q_b),
        )
    )
    @test bwd_in isa MvNormalWeightedMeanPrecision
    ξ_in, W_in = weightedmean_precision(bwd_in)
    @test ξ_in ≈ (ξ - κ * μb) .* μw
    @test W_in ≈ κ .* (μw * μw' + Σw)

    bwd_w = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :w,
            m = (out = m_out,), q = (b = q_b, in = m_in),
        )
    )
    @test bwd_w isa MvNormalWeightedMeanPrecision
    ξ_w, W_w = weightedmean_precision(bwd_w)
    @test ξ_w ≈ (ξ - κ * μb) .* μh
    @test W_w ≈ κ .* (μh * μh' + Σh)

    bwd_w_pm = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :w,
            m = (out = m_out,), q = (b = q_b, in = PointMass(x_obs)),
        )
    )
    ξ_wp, W_wp = weightedmean_precision(bwd_w_pm)
    @test ξ_wp ≈ (ξ - κ * μb) .* x_obs
    @test W_wp ≈ κ .* (x_obs * x_obs')

    bwd_b = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :b,
            m = (out = m_out,), q = (w = q_w, in = m_in),
        )
    )
    @test bwd_b isa NormalWeightedMeanPrecision
    @test collect(weightedmean_precision(bwd_b)) ≈ [ξ - κ * dot(μw, μh), κ]

    bwd_b_pm = getresult(
        @call_message_update_rule(
            node = DetLinear, target = :b,
            m = (out = m_out,), q = (w = q_w, in = PointMass(x_obs)),
        )
    )
    @test collect(weightedmean_precision(bwd_b_pm)) ≈ [ξ - κ * dot(μw, x_obs), κ]
end

@testitem "DetLinear: edge cases, Float32 preservation, and dimension checks" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, LinearAlgebra

    q_w = MvNormalMeanCovariance([1.0, -0.5], [0.2 0.0; 0.0 0.3])
    q_b = NormalMeanVariance(0.2, 0.5)
    q_in = MvNormalMeanCovariance([0.4, 1.2], [0.1 0.0; 0.0 0.2])

    # Flat (0, 0) outbound message yields exact zero-precision flat backward messages
    m_flat = NormalWeightedMeanPrecision(0.0, 0.0)
    bwd_in = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_flat,), q = (w = q_w, b = q_b)))
    bwd_w = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_flat,), q = (b = q_b, in = q_in)))
    bwd_b = getresult(@call_message_update_rule(node = DetLinear, target = :b, m = (out = m_flat,), q = (w = q_w, in = q_in)))
    @test all(iszero, weightedmean_precision(bwd_in)[1]) && all(iszero, weightedmean_precision(bwd_in)[2])
    @test all(iszero, weightedmean_precision(bwd_w)[1]) && all(iszero, weightedmean_precision(bwd_w)[2])
    @test weightedmean_precision(bwd_b) == (0.0, 0.0)

    # Negative precision on m[:out] is clamped to zero so returned precision matrices stay PSD
    m_neg = NormalWeightedMeanPrecision(0.7, -0.3)
    bwd_in_neg = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_neg,), q = (w = q_w, b = q_b)))
    bwd_w_neg = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_neg,), q = (b = q_b, in = q_in)))
    bwd_b_neg = getresult(@call_message_update_rule(node = DetLinear, target = :b, m = (out = m_neg,), q = (w = q_w, in = q_in)))
    @test all(iszero, weightedmean_precision(bwd_in_neg)[2])
    @test all(iszero, weightedmean_precision(bwd_w_neg)[2])
    @test weightedmean_precision(bwd_b_neg) == (0.7, 0.0)

    # Float32 type preservation across all four message rules
    q_w32 = MvNormalMeanCovariance(Float32[1.0, -0.5], Float32[0.2 0.0; 0.0 0.3])
    q_b32 = NormalMeanVariance(0.2f0, 0.5f0)
    q_in32 = MvNormalMeanCovariance(Float32[0.4, 1.2], Float32[0.1 0.0; 0.0 0.2])
    m_out32 = NormalWeightedMeanPrecision(0.8f0, 0.5f0)
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :out, q = (w = q_w32, b = q_b32), m = (in = q_in32,)))) === Float32
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out32,), q = (w = q_w32, b = q_b32)))) === Float32
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out32,), q = (b = q_b32, in = q_in32)))) === Float32
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :b, m = (out = m_out32,), q = (w = q_w32, in = q_in32)))) === Float32

    # Dimension mismatch throws DimensionMismatch
    q_w3 = MvNormalMeanCovariance([1.0, 2.0, 3.0], Matrix{Float64}(I, 3, 3))
    @test_throws DimensionMismatch @call_message_update_rule(node = DetLinear, target = :out, q = (w = q_w3, b = q_b), m = (in = q_in,))
    @test_throws DimensionMismatch @call_message_update_rule(node = DetLinear, target = :b, m = (out = NormalWeightedMeanPrecision(1.0, 0.5),), q = (w = q_w3, in = q_in))
end

@testitem "DetLinear: consistent FactorizedCluster marginal q(w)q(b)q(in) for Bethe free energy" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, Distributions, LinearAlgebra

    m_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.05; 0.05 0.5])
    m_b = NormalMeanVariance(0.5, 0.1)
    m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 -0.04; -0.04 0.4])
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)

    q_cl = getresult(
        @call_marginal_update_rule(
            node = DetLinear, target = (:w, :b, :in),
            m = (out = m_out, w = m_w, b = m_b, in = m_in),
        )
    )
    @test q_cl isa FactorizedCluster
    q_w, q_b, q_in = component(q_cl.joint, 1), component(q_cl.joint, 2), component(q_cl.joint, 3)

    # Fixed-point self-consistency: each factor equals inbound message * backward DetLinear message!
    bwd_w = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = q_in)))
    bwd_b = getresult(@call_message_update_rule(node = DetLinear, target = :b, m = (out = m_out,), q = (w = q_w, in = q_in)))
    bwd_in = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out,), q = (w = q_w, b = q_b)))
    @test mean(q_w) ≈ mean(prod(ClosedProd(), m_w, bwd_w)) rtol = 1.0e-10
    @test cov(q_w) ≈ cov(prod(ClosedProd(), m_w, bwd_w)) rtol = 1.0e-10
    @test mean(q_b) ≈ mean(prod(ClosedProd(), m_b, bwd_b)) rtol = 1.0e-10
    @test var(q_b) ≈ var(prod(ClosedProd(), m_b, bwd_b)) rtol = 1.0e-10
    @test mean(q_in) ≈ mean(prod(ClosedProd(), m_in, bwd_in)) rtol = 1.0e-10
    @test cov(q_in) ≈ cov(prod(ClosedProd(), m_in, bwd_in)) rtol = 1.0e-10

    # Entropy of FactorizedCluster equals exact sum of factor entropies (zero mismatch vs variable entropies!)
    @test entropy(q_cl) ≈ entropy(q_w) + entropy(q_b) + entropy(q_in) rtol = 1.0e-12

    # Flat outbound message (κ = 0) returns inbound messages immediately
    q_flat = getresult(
        @call_marginal_update_rule(
            node = DetLinear, target = (:w, :b, :in),
            m = (out = NormalWeightedMeanPrecision(0.0, 0.0), w = m_w, b = m_b, in = m_in),
        )
    )
    @test q_flat isa FactorizedCluster
    @test mean(component(q_flat.joint, 1)) ≈ mean(m_w)
    @test mean(component(q_flat.joint, 2)) ≈ mean(m_b)
    @test mean(component(q_flat.joint, 3)) ≈ mean(m_in)

    # Observed PointMass input returns consistent FactorizedCluster((:w,) => q_w, (:b,) => q_b, (:in,) => PointMass)
    x_obs = [2.0, 1.0]
    q_pm = getresult(
        @call_marginal_update_rule(
            node = DetLinear, target = (:w, :b, :in),
            m = (out = m_out, w = m_w, b = m_b, in = PointMass(x_obs)),
        )
    )
    @test q_pm isa FactorizedCluster
    q_wp, q_bp, q_inp = component(q_pm.joint, 1), component(q_pm.joint, 2), component(q_pm.joint, 3)
    @test q_inp == PointMass(x_obs)
    bwd_wp = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_bp, in = q_inp)))
    bwd_bp = getresult(@call_message_update_rule(node = DetLinear, target = :b, m = (out = m_out,), q = (w = q_wp, in = q_inp)))
    @test mean(q_wp) ≈ mean(prod(ClosedProd(), m_w, bwd_wp)) rtol = 1.0e-10
    @test cov(q_wp) ≈ cov(prod(ClosedProd(), m_w, bwd_wp)) rtol = 1.0e-10
    @test mean(q_bp) ≈ mean(prod(ClosedProd(), m_b, bwd_bp)) rtol = 1.0e-10
    @test var(q_bp) ≈ var(prod(ClosedProd(), m_b, bwd_bp)) rtol = 1.0e-10
end

@testitem "DetLinear: constant PointMass bias (folded-bias layers)" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, Distributions, LinearAlgebra

    q_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.05; 0.05 0.5])
    m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 -0.04; -0.04 0.4])
    x_obs = [2.0, 1.0]
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)
    μw, Σw = mean_cov(q_w)
    μh, Σh = mean_cov(m_in)
    ξ, κ = weightedmean_precision(m_out)

    for bval in (0.0, 0.5)
        q_b = PointMass(bval)

        # Forward (:out): latent and observed inputs, zero bias variance
        fwd = getresult(@call_message_update_rule(node = DetLinear, target = :out, q = (w = q_w, b = q_b), m = (in = m_in,)))
        @test fwd isa NormalMeanVariance
        @test mean(fwd) ≈ dot(μw, μh) + bval
        @test var(fwd) ≈ dot(μw, Σh, μw) + dot(μh, Σw, μh) + tr(Σw * Σh)

        fwd_pm = getresult(@call_message_update_rule(node = DetLinear, target = :out, q = (w = q_w, b = q_b), m = (in = PointMass(x_obs),)))
        @test mean(fwd_pm) ≈ dot(μw, x_obs) + bval
        @test var(fwd_pm) ≈ dot(x_obs, Σw, x_obs)

        # Backward (:in, :w)
        bwd_in = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out,), q = (w = q_w, b = q_b)))
        ξ_in, W_in = weightedmean_precision(bwd_in)
        @test ξ_in ≈ (ξ - κ * bval) .* μw
        @test W_in ≈ κ .* (μw * μw' + Σw)

        bwd_w = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = m_in)))
        ξ_w, W_w = weightedmean_precision(bwd_w)
        @test ξ_w ≈ (ξ - κ * bval) .* μh
        @test W_w ≈ κ .* (μh * μh' + Σh)

        bwd_w_pm = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = PointMass(x_obs))))
        ξ_wp, W_wp = weightedmean_precision(bwd_w_pm)
        @test ξ_wp ≈ (ξ - κ * bval) .* x_obs
        @test W_wp ≈ κ .* (x_obs * x_obs')

        # Marginal (:w, :b, :in): observed input (exact 1-step) and latent input (self-consistent fixed point)
        q_obs = getresult(@call_marginal_update_rule(node = DetLinear, target = (:w, :b, :in), m = (out = m_out, w = q_w, b = q_b, in = PointMass(x_obs))))
        @test q_obs isa FactorizedCluster
        q_wo, q_bo, q_ino = component(q_obs.joint, 1), component(q_obs.joint, 2), component(q_obs.joint, 3)
        @test q_bo == q_b && q_ino == PointMass(x_obs)
        @test mean(q_wo) ≈ mean(prod(ClosedProd(), q_w, bwd_w_pm)) rtol = 1.0e-12
        @test cov(q_wo) ≈ cov(prod(ClosedProd(), q_w, bwd_w_pm)) rtol = 1.0e-12

        q_lat = getresult(@call_marginal_update_rule(node = DetLinear, target = (:w, :b, :in), m = (out = m_out, w = q_w, b = q_b, in = m_in)))
        q_wl, q_bl, q_inl = component(q_lat.joint, 1), component(q_lat.joint, 2), component(q_lat.joint, 3)
        @test q_bl == q_b
        bw_wl = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_bl, in = q_inl)))
        bw_inl = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out,), q = (w = q_wl, b = q_bl)))
        @test mean(q_wl) ≈ mean(prod(ClosedProd(), q_w, bw_wl)) rtol = 1.0e-10
        @test cov(q_wl) ≈ cov(prod(ClosedProd(), q_w, bw_wl)) rtol = 1.0e-10
        @test mean(q_inl) ≈ mean(prod(ClosedProd(), m_in, bw_inl)) rtol = 1.0e-10
        @test cov(q_inl) ≈ cov(prod(ClosedProd(), m_in, bw_inl)) rtol = 1.0e-10
    end

    # Float32 preservation with PointMass bias
    q_w32 = MvNormalMeanCovariance(Float32[1.0, -0.5], Float32[0.2 0.0; 0.0 0.3])
    q_b32 = PointMass(0.2f0)
    q_in32 = MvNormalMeanCovariance(Float32[0.4, 1.2], Float32[0.1 0.0; 0.0 0.2])
    m_out32 = NormalWeightedMeanPrecision(0.8f0, 0.5f0)
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :out, q = (w = q_w32, b = q_b32), m = (in = q_in32,)))) === Float32
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out32,), q = (w = q_w32, b = q_b32)))) === Float32
    @test eltype(getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out32,), q = (b = q_b32, in = q_in32)))) === Float32
end

@testitem "DetLinear: backward precision rules allocate only one d×d matrix" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, LinearAlgebra

    d = 128
    μ = collect(range(-1.0, 1.0; length = d))
    Σ = Matrix{Float64}(I, d, d) + 0.01 .* ones(d, d)
    q_mv = MvNormalMeanCovariance(μ, Σ)
    q_pm = PointMass(μ)
    q_b = PointMass(0.3)
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)
    ξ, κ = weightedmean_precision(m_out)

    # Warm up
    r_in = getresult(@call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out,), q = (w = q_mv, b = q_b)))
    r_w = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = q_mv)))
    r_wp = getresult(@call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = q_pm)))

    # Exact values and symmetry
    ξ_in, W_in = weightedmean_precision(r_in)
    ξ_w, W_w = weightedmean_precision(r_w)
    ξ_wp, W_wp = weightedmean_precision(r_wp)
    @test ξ_in ≈ (ξ - κ * 0.3) .* μ
    @test W_in ≈ κ .* (μ * μ' + Σ)
    @test issymmetric(W_in)
    @test W_w ≈ κ .* (μ * μ' + Σ)
    @test issymmetric(W_w)
    @test W_wp ≈ κ .* (μ * μ')
    @test issymmetric(W_wp)

    # Only the output W (d×d) and ξ (d) should be allocated — no temporary d×d matrices
    single_out_bytes = sizeof(Float64) * (d * d + d)
    alloc_in = @allocated @call_message_update_rule(node = DetLinear, target = :in, m = (out = m_out,), q = (w = q_mv, b = q_b))
    alloc_w = @allocated @call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = q_mv))
    alloc_wp = @allocated @call_message_update_rule(node = DetLinear, target = :w, m = (out = m_out,), q = (b = q_b, in = q_pm))
    @test alloc_in < 1.5 * single_out_bytes
    @test alloc_w < 1.5 * single_out_bytes
    @test alloc_wp < 1.5 * single_out_bytes
end

@testitem "DetLinear: inplace backward rules allocate zero bytes with preallocated output" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, LinearAlgebra
    using MessagePassingRulesBase: RuleContext, Target, RuleArgs, NoAnnotations, find_message_rule, execute_rule

    d = 128
    μ = collect(range(-1.0, 1.0; length = d))
    Σ = Matrix{Float64}(I, d, d) + 0.01 .* ones(d, d)
    q_mv = MvNormalMeanCovariance(μ, Σ)
    q_pm = PointMass(μ)
    q_b = PointMass(0.3)
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)
    m_zero = NormalWeightedMeanPrecision(0.0, 0.0)
    ξ, κ = weightedmean_precision(m_out)
    algo = DefaultAlgorithm()
    ctx = RuleContext()
    ann = NoAnnotations()

    for (tgt, args, expected_W) in (
        (Target(:in), RuleArgs(m = (out = m_out,), q = (w = q_mv, b = q_b)), κ .* (μ * μ' + Σ)),
        (Target(:w),  RuleArgs(m = (out = m_out,), q = (b = q_b, in = q_mv)), κ .* (μ * μ' + Σ)),
        (Target(:w),  RuleArgs(m = (out = m_out,), q = (b = q_b, in = q_pm)), κ .* (μ * μ')),
    )
        spec = find_message_rule(DetLinear, tgt, algo, args)
        @test spec.inplace
        out_buf = spec.prealloc(algo, ctx, args, tgt)
        # Warm up
        res = execute_rule(spec, out_buf, nothing, algo, ctx, args, ann, tgt)
        @test res === out_buf
        ξ_out, W_out = weightedmean_precision(res)
        @test ξ_out ≈ (ξ - κ * 0.3) .* μ
        @test W_out ≈ expected_W
        @test issymmetric(W_out)
        # Zero allocations when reusing out_buf
        @test (@allocated execute_rule(spec, out_buf, nothing, algo, ctx, args, ann, tgt)) == 0

        # Zero incoming message must clear stale buffer entries without allocating
        zargs = tgt == Target(:in) ?
            RuleArgs(m = (out = m_zero,), q = (w = q_mv, b = q_b)) :
            RuleArgs(m = (out = m_zero,), q = (b = q_b, in = args.q[:in]))
        zres = execute_rule(spec, out_buf, nothing, algo, ctx, zargs, ann, tgt)
        @test zres === out_buf
        zξ, zW = weightedmean_precision(zres)
        @test iszero(zξ) && iszero(zW)
        @test (@allocated execute_rule(spec, out_buf, nothing, algo, ctx, zargs, ann, tgt)) == 0
    end
end

@testitem "DetLinear: forward (:out) allocates zero bytes with scratch on MvNormalWeightedMeanPrecision" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, ExponentialFamily, BayesBase, LinearAlgebra
    using MessagePassingRulesBase: RuleContext, Target, RuleArgs, NoAnnotations, find_message_rule, rule_scratch, execute_rule

    d = 128
    μw = collect(range(-0.5, 0.5; length = d))
    μh = collect(range(0.1, 1.0; length = d))
    W = Matrix{Float64}(I, d, d) * 2.0 + 0.01 .* ones(d, d)
    q_w = MvNormalWeightedMeanPrecision(W * μw, W)
    q_b = PointMass(0.3)
    m_in = MvNormalWeightedMeanPrecision(W * μh, W)
    algo = DefaultAlgorithm()
    ctx = RuleContext()
    ann = NoAnnotations()
    tgt = Target(:out)
    args = RuleArgs(q = (w = q_w, b = q_b), m = (in = m_in,))
    spec = find_message_rule(DetLinear, tgt, algo, args)
    sc = rule_scratch(spec, algo, ctx, args, tgt)
    @test sc !== nothing

    # Reference values via fresh mean_cov
    Σ = inv(W)
    expected_m = dot(μw, μh) + 0.3
    expected_v = dot(μw, Σ, μw) + dot(μh, Σ, μh) + dot(Σ, Σ)

    run_once(s, sc, a, c, ar, an, t) = execute_rule(s, nothing, sc, a, c, ar, an, t)
    res = run_once(spec, sc, algo, ctx, args, ann, tgt)
    m, v = mean_var(res)
    @test m ≈ expected_m
    @test v ≈ expected_v
    @test (@allocated run_once(spec, sc, algo, ctx, args, ann, tgt)) == 0
end
