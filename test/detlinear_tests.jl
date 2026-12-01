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
    fwd = getresult(@call_message_update_rule(
        node = DetLinear, target = :out,
        q = (w = q_w, b = q_b), m = (in = m_in,),
    ))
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
    fwd_pm = getresult(@call_message_update_rule(
        node = DetLinear, target = :out,
        q = (w = q_w, b = q_b), m = (in = PointMass(x_obs),),
    ))
    @test mean(fwd_pm) ≈ dot(μw, x_obs) + μb
    @test var(fwd_pm) ≈ dot(x_obs, Σw, x_obs) + vb

    # Backward (:in, :w, :b)
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)
    ξ, κ = weightedmean_precision(m_out)

    bwd_in = getresult(@call_message_update_rule(
        node = DetLinear, target = :in,
        m = (out = m_out,), q = (w = q_w, b = q_b),
    ))
    @test bwd_in isa MvNormalWeightedMeanPrecision
    ξ_in, W_in = weightedmean_precision(bwd_in)
    @test ξ_in ≈ (ξ - κ * μb) .* μw
    @test W_in ≈ κ .* (μw * μw' + Σw)

    bwd_w = getresult(@call_message_update_rule(
        node = DetLinear, target = :w,
        m = (out = m_out,), q = (b = q_b, in = m_in),
    ))
    @test bwd_w isa MvNormalWeightedMeanPrecision
    ξ_w, W_w = weightedmean_precision(bwd_w)
    @test ξ_w ≈ (ξ - κ * μb) .* μh
    @test W_w ≈ κ .* (μh * μh' + Σh)

    bwd_w_pm = getresult(@call_message_update_rule(
        node = DetLinear, target = :w,
        m = (out = m_out,), q = (b = q_b, in = PointMass(x_obs)),
    ))
    ξ_wp, W_wp = weightedmean_precision(bwd_w_pm)
    @test ξ_wp ≈ (ξ - κ * μb) .* x_obs
    @test W_wp ≈ κ .* (x_obs * x_obs')

    bwd_b = getresult(@call_message_update_rule(
        node = DetLinear, target = :b,
        m = (out = m_out,), q = (w = q_w, in = m_in),
    ))
    @test bwd_b isa NormalWeightedMeanPrecision
    @test collect(weightedmean_precision(bwd_b)) ≈ [ξ - κ * dot(μw, μh), κ]

    bwd_b_pm = getresult(@call_message_update_rule(
        node = DetLinear, target = :b,
        m = (out = m_out,), q = (w = q_w, in = PointMass(x_obs)),
    ))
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

@testitem "DetLinear: exact RTS joint marginal q(w, b, in) and Bethe free energy entropy" begin
    using DeltaMessagePassingRules, MessagePassingRulesBase, MessagePassingRulesApproximations, ExponentialFamily, BayesBase, Distributions, LinearAlgebra

    m_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.05; 0.05 0.5])
    m_b = NormalMeanVariance(0.5, 0.1)
    m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 -0.04; -0.04 0.4])
    m_out = NormalWeightedMeanPrecision(1.2, 0.4)

    q_joint = getresult(@call_marginal_update_rule(
        node = DetLinear, target = (:w, :b, :in),
        m = (out = m_out, w = m_w, b = m_b, in = m_in),
    ))
    @test q_joint isa JointNormal
    μ_j, Σ_j = mean_cov(q_joint)
    @test length(μ_j) == 5
    @test isposdef(Symmetric(Σ_j))

    # Cross-check against smoothRTS directly using exact moments
    μw, Σw = mean_cov(m_w); μb, vb = mean_var(m_b); μh, Σh = mean_cov(m_in)
    μ_fw, Σ_fw = mean_cov(convert(JointNormal, (μw, μb, μh), (Σw, vb, Σh)))
    μ̃ = dot(μw, μh) + μb
    ṽ = dot(μw, Σh, μw) + dot(μh, Σw, μh) + tr(Σw * Σh) + vb
    C = vcat(Σw * μh, vb, Σh * μw)
    μ_rts, Σ_rts = smoothRTS(μ̃, ṽ, C, μ_fw, Σ_fw, mean(m_out), var(m_out))
    @test μ_j ≈ μ_rts rtol = 1.0e-12
    @test Σ_j ≈ Σ_rts rtol = 1.0e-12

    # Matrix determinant lemma identity for differential entropy H[q(w, b, in)]
    κ = precision(m_out)
    expected_entropy = entropy(m_w) + entropy(m_b) + entropy(m_in) +
        0.5 * log((1 + κ * tr(Σw * Σh)) / (1 + κ * ṽ))
    @test entropy(q_joint) ≈ expected_entropy rtol = 1.0e-12

    # Flat outbound message (κ = 0) leaves joint equal to product of inbound messages
    q_flat = getresult(@call_marginal_update_rule(
        node = DetLinear, target = (:w, :b, :in),
        m = (out = NormalWeightedMeanPrecision(0.0, 0.0), w = m_w, b = m_b, in = m_in),
    ))
    μ_fl, Σ_fl = mean_cov(q_flat)
    @test μ_fl ≈ μ_fw
    @test Σ_fl ≈ Σ_fw

    # Observed PointMass input returns FactorizedCluster with exact linear-Gaussian posterior on (w, b)
    x_obs = [2.0, 1.0]
    q_pm = getresult(@call_marginal_update_rule(
        node = DetLinear, target = (:w, :b, :in),
        m = (out = m_out, w = m_w, b = m_b, in = PointMass(x_obs)),
    ))
    @test q_pm isa FactorizedCluster
    # Exact conjugate linear-Gaussian posterior for y = [x; 1]ᵀ [w; b]
    a = vcat(x_obs, 1.0)
    Λ_prior = inv(Matrix(Symmetric(cat(Σw, vb; dims = (1, 2)))))
    ξ_prior = Λ_prior * vcat(μw, μb)
    ξ_out, κ_out = weightedmean_precision(m_out)
    Λ_post = Λ_prior + κ_out * (a * a')
    μ_post = Λ_post \ (ξ_prior + ξ_out * a)
    Σ_post = inv(Λ_post)
    q_wb = component(q_pm.joint, 1)
    μ_wb, Σ_wb = mean_cov(q_wb)
    @test μ_wb ≈ μ_post rtol = 1.0e-12
    @test Σ_wb ≈ Σ_post rtol = 1.0e-12
end
