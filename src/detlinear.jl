"""
    DetLinear

The deterministic affine (bilinear linear) node, `out = dot(w, in) + b`, with no additive noise.
It is a deterministic node whose density is the Dirac delta `δ(out - (wᵀ in + b))`, designed for
bilinear layers in Bayesian neural networks and latent-factor models where both the weights `w`
and the input `in` are multivariate Gaussians (or `in` is an observed `PointMass` vector).

Its interfaces are:

- `out`: scalar output (`UnivariateNormalDistributionsFamily`);
- `w`: weight vector (`MultivariateNormalDistributionsFamily`);
- `b`: scalar bias (`UnivariateNormalDistributionsFamily`);
- `in`: input vector (`MultivariateNormalDistributionsFamily` or `PointMass`).

Its rules run under [`DefaultAlgorithm`](@extref MessagePassingRulesBase.DefaultAlgorithm), so a
model names no algorithm:

- towards `out`: exact moment-matched Gaussian of `wᵀ in + b` given `q(w)`, `q(b)` and `m(in)`:
  mean `μ_wᵀ μ_h + μ_b` and variance `μ_wᵀ Σ_h μ_w + μ_hᵀ Σ_w μ_h + tr(Σ_w Σ_h) + v_b`;
- towards `in`, `w` and `b`: closed-form quadratic pullback of the Gaussian site `m(out)`
  (with weighted mean `ξ` and precision `κ ≥ 0`) in expectation over the other inputs' marginals;
- the joint marginal `q(w, b, in)`: exact second-order Rauch–Tung–Striebel Gaussian joint from
  the inbound messages on `out`, `w`, `b` and `in`, which supplies `-H[q(w, b, in)]` for the
  Bethe free energy without quadrature.

Because the forward rule uses `m(in)` while the backward rules read `q(w)`, `q(b)` and `q(in)`,
a model initialises the marginals of `w`, `b` and (when latent) `in`. Compared with `SoftDot`,
`DetLinear` introduces no artificial transition noise precision `γ`, preserving forward weight
uncertainty and avoiding `γ tr(Σ_w Σ_h)` variance shrinkage in deeper networks.

# Examples

```jldoctest
julia> q_w = MvNormalMeanCovariance([1.0, -2.0], [0.25 0.0; 0.0 0.5]);

julia> q_b = NormalMeanVariance(0.5, 0.1);

julia> m_in = MvNormalMeanCovariance([2.0, 1.0], [0.2 0.0; 0.0 0.4]);

julia> res = @call_message_update_rule(
           node = DetLinear, target = :out,
           q = (w = q_w, b = q_b), m = (in = m_in,),
       );

julia> all(mean_var(getresult(res)) .≈ (0.5, 3.65))
true
```

See also [`DeltaFn`](@ref).
"""
struct DetLinear end

# Node function `out = dot(w, in) + b`
DetLinear(w, b, in) = dot(w, in) + b

@define_factor_node(
    node = DetLinear,
    type = Deterministic,
    interfaces = [:out, :w, :b, :in],
)

@define_dependencies(
    node = DetLinear,
    algorithm = DefaultAlgorithm,
    dependencies = [
        :out => (q[:w], q[:b], m[:in]),
        :in  => (m[:out], q[:w], q[:b]),
        :w   => (m[:out], q[:b], q[:in]),
        :b   => (m[:out], q[:w], q[:in]),
    ],
    free_energy_partition = [(:out,), (:w, :b, :in)],
)

const _DetLinearInput = Union{MultivariateNormalDistributionsFamily, PointMass}

@inline _detlinear_in_stats(d::MultivariateNormalDistributionsFamily) = mean_cov(d)
@inline _detlinear_in_stats(d::PointMass) = (mean(d), nothing)

@inline function _detlinear_check_dims(μw, μh)
    length(μw) == length(μh) || throw(
        DimensionMismatch("DetLinear expects `w` and `in` of equal length; got $(length(μw)) and $(length(μh))"),
    )
    return nothing
end

# Forward (:out): exact first and second moments of wᵀ in + b
@define_message_update_rule(
    node = DetLinear, target = :out, pure = true,
    args = (
        q[:w]::MultivariateNormalDistributionsFamily,
        q[:b]::UnivariateNormalDistributionsFamily,
        m[:in]::_DetLinearInput,
    ),
    body = (args) -> begin
        μw, Σw = mean_cov(args.q[:w])
        μb, vb = mean_var(args.q[:b])
        μh, Σh = _detlinear_in_stats(args.m[:in])
        _detlinear_check_dims(μw, μh)
        m_out = dot(μw, μh) + μb
        v_out = if isnothing(Σh)
            dot(μh, Σw, μh) + vb
        else
            dot(μw, Σh, μw) + dot(μh, Σw, μh) + dot(Σw, Σh) + vb
        end
        T = typeof(float(m_out))
        NormalMeanVariance(convert(T, m_out), max(convert(T, v_out), eps(T)))
    end,
)

# Backward (:in): quadratic pullback of m[:out] = (ξ, κ) through q(w), q(b)
@define_message_update_rule(
    node = DetLinear, target = :in, pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        q[:w]::MultivariateNormalDistributionsFamily,
        q[:b]::UnivariateNormalDistributionsFamily,
    ),
    body = (args) -> begin
        ξ, κ = weightedmean_precision(args.m[:out])
        μw, Σw = mean_cov(args.q[:w])
        μb = mean(args.q[:b])
        T = promote_type(typeof(float(ξ)), eltype(μw), typeof(float(μb)))
        d = length(μw)
        if iszero(ξ) && iszero(κ)
            return MvNormalWeightedMeanPrecision(zeros(T, d), zeros(T, d, d))
        end
        κp = max(convert(T, κ), zero(T))
        ξ_in = (convert(T, ξ) - κp * convert(T, μb)) .* convert(AbstractVector{T}, μw)
        W_in = κp .* (μw * μw' .+ Σw)
        MvNormalWeightedMeanPrecision(ξ_in, Matrix{T}(Symmetric(W_in)))
    end,
)

# Backward (:w): quadratic pullback of m[:out] = (ξ, κ) through q(in), q(b)
@define_message_update_rule(
    node = DetLinear, target = :w, pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        q[:b]::UnivariateNormalDistributionsFamily,
        q[:in]::_DetLinearInput,
    ),
    body = (args) -> begin
        ξ, κ = weightedmean_precision(args.m[:out])
        μh, Σh = _detlinear_in_stats(args.q[:in])
        μb = mean(args.q[:b])
        T = promote_type(typeof(float(ξ)), eltype(μh), typeof(float(μb)))
        d = length(μh)
        if iszero(ξ) && iszero(κ)
            return MvNormalWeightedMeanPrecision(zeros(T, d), zeros(T, d, d))
        end
        κp = max(convert(T, κ), zero(T))
        ξ_w = (convert(T, ξ) - κp * convert(T, μb)) .* convert(AbstractVector{T}, μh)
        W_w = isnothing(Σh) ? (κp .* (μh * μh')) : (κp .* (μh * μh' .+ Σh))
        MvNormalWeightedMeanPrecision(ξ_w, Matrix{T}(Symmetric(W_w)))
    end,
)

# Backward (:b): quadratic pullback of m[:out] = (ξ, κ) through q(w), q(in)
@define_message_update_rule(
    node = DetLinear, target = :b, pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        q[:w]::MultivariateNormalDistributionsFamily,
        q[:in]::_DetLinearInput,
    ),
    body = (args) -> begin
        ξ, κ = weightedmean_precision(args.m[:out])
        μw = mean(args.q[:w])
        μh = mean(args.q[:in])
        _detlinear_check_dims(μw, μh)
        T = promote_type(typeof(float(ξ)), eltype(μw), eltype(μh))
        if iszero(ξ) && iszero(κ)
            return NormalWeightedMeanPrecision(zero(T), zero(T))
        end
        κp = max(convert(T, κ), zero(T))
        NormalWeightedMeanPrecision(convert(T, ξ) - κp * convert(T, dot(μw, μh)), κp)
    end,
)

# Joint marginal q(w, b, in) for Bethe free energy (-H[q(w, b, in)]):
# Exact closed-form second-order RTS Gaussian update using exact forward variance and
# cross-covariance C = [Σ_w μ_h; v_b; Σ_h μ_w], rank-1 update with zero matrix inversions.
@define_marginal_update_rule(
    node = DetLinear, target = (:w, :b, :in), pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        m[:w]::MultivariateNormalDistributionsFamily,
        m[:b]::UnivariateNormalDistributionsFamily,
        m[:in]::_DetLinearInput,
    ),
    body = (args) -> begin
        ξ_out, κ_out = weightedmean_precision(args.m[:out])
        μw, Σw = mean_cov(args.m[:w])
        μb, vb = mean_var(args.m[:b])
        μh, Σh = _detlinear_in_stats(args.m[:in])
        _detlinear_check_dims(μw, μh)
        d = length(μw)
        T = promote_type(typeof(float(ξ_out)), eltype(μw), typeof(float(μb)), eltype(μh))
        κp = max(convert(T, κ_out), zero(T))
        ξt = convert(T, ξ_out)
        μ̃ = convert(T, dot(μw, μh) + μb)

        if isnothing(Σh)
            # Observed `in = PointMass(x)`: exact linear-Gaussian joint over (w, b)
            ṽ = convert(T, dot(μh, Σw, μh) + vb)
            g = inv(one(T) + κp * ṽ)
            r = ξt - κp * μ̃
            c_w = Σw * μh
            C = Vector{T}(undef, d + 1)
            @inbounds for i in 1:d
                C[i] = c_w[i]
            end
            C[d + 1] = vb

            μ_wb = Vector{T}(undef, d + 1)
            @inbounds for i in 1:d
                μ_wb[i] = μw[i] + (g * r) * C[i]
            end
            μ_wb[d + 1] = μb + (g * r) * C[d + 1]

            Σ_wb = zeros(T, d + 1, d + 1)
            @inbounds for j in 1:d, i in 1:d
                Σ_wb[i, j] = Σw[i, j]
            end
            Σ_wb[d + 1, d + 1] = vb
            s = g * κp
            @inbounds for j in 1:(d + 1), i in 1:(d + 1)
                Σ_wb[i, j] -= s * C[i] * C[j]
            end
            q_wb = JointNormal(MvNormalMeanCovariance(μ_wb, Matrix{T}(Symmetric(Σ_wb))), ((d,), ()))
            return FactorizedCluster((:w, :b) => q_wb, (:in,) => args.m[:in])
        end

        # Full latent case: exact second-order RTS joint over (w, b, in)
        ṽ = convert(T, dot(μw, Σh, μw) + dot(μh, Σw, μh) + dot(Σw, Σh) + vb)
        g = inv(one(T) + κp * ṽ)
        r = ξt - κp * μ̃
        c_w = Σw * μh
        c_h = Σh * μw
        n = 2d + 1
        C = Vector{T}(undef, n)
        @inbounds for i in 1:d
            C[i] = c_w[i]
            C[d + 1 + i] = c_h[i]
        end
        C[d + 1] = vb

        μ_joint = Vector{T}(undef, n)
        @inbounds for i in 1:d
            μ_joint[i] = μw[i] + (g * r) * C[i]
            μ_joint[d + 1 + i] = μh[i] + (g * r) * C[d + 1 + i]
        end
        μ_joint[d + 1] = μb + (g * r) * C[d + 1]

        Σ_joint = zeros(T, n, n)
        @inbounds for j in 1:d, i in 1:d
            Σ_joint[i, j] = Σw[i, j]
            Σ_joint[d + 1 + i, d + 1 + j] = Σh[i, j]
        end
        Σ_joint[d + 1, d + 1] = vb
        s = g * κp
        @inbounds for j in 1:n, i in 1:n
            Σ_joint[i, j] -= s * C[i] * C[j]
        end
        return JointNormal(MvNormalMeanCovariance(μ_joint, Matrix{T}(Symmetric(Σ_joint))), ((d,), (), (d,)))
    end,
)
