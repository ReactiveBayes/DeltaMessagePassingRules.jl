"""
    DetLinear

The deterministic affine (bilinear linear) node, `out = dot(w, in) + b`, with no additive noise.
It is a deterministic node whose density is the Dirac delta `δ(out - (wᵀ in + b))`, designed for
bilinear layers in Bayesian neural networks and latent-factor models where both the weights `w`
and the input `in` are multivariate Gaussians (or `in` is an observed `PointMass` vector).

Its interfaces are:

- `out`: scalar output (`UnivariateNormalDistributionsFamily`);
- `w`: weight vector (`MultivariateNormalDistributionsFamily`);
- `b`: scalar bias (`UnivariateNormalDistributionsFamily` or `PointMass`, e.g. `0.0` when folding the bias into `w`);
- `in`: input vector (`MultivariateNormalDistributionsFamily` or `PointMass`).

Its rules run under [`DefaultAlgorithm`](@extref MessagePassingRulesBase.DefaultAlgorithm), so a
model names no algorithm:

- towards `out`: exact moment-matched Gaussian of `wᵀ in + b` given `q(w)`, `q(b)` and `m(in)`:
  mean `μ_wᵀ μ_h + μ_b` and variance `μ_wᵀ Σ_h μ_w + μ_hᵀ Σ_w μ_h + tr(Σ_w Σ_h) + v_b`;
- towards `in`, `w` and `b`: closed-form quadratic pullback of the Gaussian site `m(out)`
  (with weighted mean `ξ` and precision `κ ≥ 0`) in expectation over the other inputs' marginals;
- the joint marginal `q(w, b, in)`: factorized mean-field `FactorizedCluster` matching the
  `q(w)q(b)q(in)` factorization of the backward rules, which supplies `-H[q(w)] - H[q(b)] - H[q(in)]`
  consistently for the Bethe free energy without quadrature.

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
        :in => (m[:out], q[:w], q[:b]),
        :w => (m[:out], q[:b], q[:in]),
        :b => (m[:out], q[:w], q[:in]),
    ],
    free_energy_partition = [(:out,), (:w, :b, :in)],
)

const _DetLinearInput = Union{MultivariateNormalDistributionsFamily, PointMass}
const _DetLinearBias = Union{UnivariateNormalDistributionsFamily, PointMass}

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
        q[:b]::_DetLinearBias,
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

@inline function _detlinear_prec_matrix(::Type{T}, κp::T, μ::AbstractVector, Σ) where {T}
    d = length(μ)
    W = Matrix{T}(undef, d, d)
    @inbounds for j in 1:d
        κμj = κp * convert(T, μ[j])
        if isnothing(Σ)
            @simd for i in 1:j
                W[i, j] = convert(T, μ[i]) * κμj
            end
        else
            @simd for i in 1:j
                W[i, j] = convert(T, μ[i]) * κμj + κp * convert(T, Σ[i, j])
            end
        end
    end
    @inbounds for j in 1:d, i in (j + 1):d
        W[i, j] = W[j, i]
    end
    return W
end

# Backward (:in): quadratic pullback of m[:out] = (ξ, κ) through q(w), q(b)
@define_message_update_rule(
    node = DetLinear, target = :in, pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        q[:w]::MultivariateNormalDistributionsFamily,
        q[:b]::_DetLinearBias,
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
        MvNormalWeightedMeanPrecision(ξ_in, _detlinear_prec_matrix(T, κp, μw, Σw))
    end,
)

# Backward (:w): quadratic pullback of m[:out] = (ξ, κ) through q(in), q(b)
@define_message_update_rule(
    node = DetLinear, target = :w, pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        q[:b]::_DetLinearBias,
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
        MvNormalWeightedMeanPrecision(ξ_w, _detlinear_prec_matrix(T, κp, μh, Σh))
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

# Joint marginal q(w, b, in) for Bethe free energy:
# Consistent with the mean-field backward rules `q(w)q(b)q(in)`, returns a `FactorizedCluster`
# whose factors are the fixed-point mean-field marginals under the inbound messages `(m_out, m_w, m_b, m_in)`,
# so that `-H[q(w, b, in)] = -(H[q(w)] + H[q(b)] + H[q(in)])` cancels the variable entropies exactly.
@define_marginal_update_rule(
    node = DetLinear, target = (:w, :b, :in), pure = true,
    args = (
        m[:out]::UnivariateNormalDistributionsFamily,
        m[:w]::MultivariateNormalDistributionsFamily,
        m[:b]::_DetLinearBias,
        m[:in]::_DetLinearInput,
    ),
    body = (args) -> begin
        ξ_out, κ_out = weightedmean_precision(args.m[:out])
        ξw0, Ww0 = weightedmean_precision(args.m[:w])
        b_fixed = args.m[:b] isa PointMass
        μb0 = mean(args.m[:b])
        μh0, Σh0 = _detlinear_in_stats(args.m[:in])
        _detlinear_check_dims(ξw0, μh0)
        T = promote_type(typeof(float(ξ_out)), eltype(ξw0), typeof(float(μb0)), eltype(μh0))
        κp = max(convert(T, κ_out), zero(T))
        ξt = convert(T, ξ_out)

        if iszero(ξt) && iszero(κp)
            return FactorizedCluster((:w,) => args.m[:w], (:b,) => args.m[:b], (:in,) => args.m[:in])
        end

        ξw0_t = convert(Vector{T}, ξw0)
        Ww0_t = Matrix{T}(Ww0)
        μb_t = convert(T, μb0)
        ξb0_t, wb0_t = if b_fixed
            (zero(T), zero(T))
        else
            ξb0, wb0 = weightedmean_precision(args.m[:b])
            (convert(T, ξb0), convert(T, wb0))
        end
        wb_post = wb0_t + κp

        # Initialize factor marginals from inbound messages
        μw, Σw = mean_cov(args.m[:w])
        μw_t = Vector{T}(μw)
        Σw_t = Matrix{T}(Σw)

        if isnothing(Σh0)
            # Observed `in = PointMass(x)`: closed form when `b` is also a PointMass, else coordinate fixed point for q(w)q(b)
            x_t = Vector{T}(μh0)
            Ww_post = Matrix{T}(Symmetric(Ww0_t .+ κp .* (x_t * x_t')))
            if b_fixed
                q_w = MvNormalWeightedMeanPrecision(ξw0_t .+ (ξt - κp * μb_t) .* x_t, Ww_post)
                return FactorizedCluster((:w,) => q_w, (:b,) => args.m[:b], (:in,) => args.m[:in])
            end
            Fw = cholesky(Symmetric(Ww_post))
            for _ in 1:20
                μw_old = μw_t
                μb_old = μb_t
                μw_t = Fw \ (ξw0_t .+ (ξt - κp * μb_t) .* x_t)
                μb_t = (ξb0_t + ξt - κp * dot(μw_t, x_t)) / wb_post
                if norm(μw_t - μw_old) + abs(μb_t - μb_old) <= convert(T, 1.0e-11) * (one(T) + norm(μw_t) + abs(μb_t))
                    break
                end
            end
            q_w = MvNormalWeightedMeanPrecision(ξw0_t .+ (ξt - κp * μb_t) .* x_t, Ww_post)
            q_b = NormalWeightedMeanPrecision(ξb0_t + ξt - κp * dot(μw_t, x_t), wb_post)
            return FactorizedCluster((:w,) => q_w, (:b,) => q_b, (:in,) => args.m[:in])
        end

        # Full latent `in` case: coordinate fixed point for q(w)q(b)q(in) (with fixed `b` if PointMass)
        ξh0, Wh0 = weightedmean_precision(args.m[:in])
        ξh0_t = convert(Vector{T}, ξh0)
        Wh0_t = Matrix{T}(Wh0)
        μh_t = Vector{T}(μh0)
        Σh_t = Matrix{T}(Σh0)

        ξw_post = copy(ξw0_t)
        Ww_post = copy(Ww0_t)
        ξh_post = copy(ξh0_t)
        Wh_post = copy(Wh0_t)

        for _ in 1:25
            μw_old = μw_t
            μh_old = μh_t
            μb_old = μb_t

            # Update q(w) given q(b), q(in)
            ξw_post = ξw0_t .+ (ξt - κp * μb_t) .* μh_t
            Ww_post = Matrix{T}(Symmetric(Ww0_t .+ κp .* (μh_t * μh_t' .+ Σh_t)))
            Fw = cholesky(Symmetric(Ww_post))
            μw_t = Fw \ ξw_post
            Σw_t = inv(Fw)

            # Update q(b) given q(w), q(in)
            if !b_fixed
                μb_t = (ξb0_t + ξt - κp * dot(μw_t, μh_t)) / wb_post
            end

            # Update q(in) given q(w), q(b)
            ξh_post = ξh0_t .+ (ξt - κp * μb_t) .* μw_t
            Wh_post = Matrix{T}(Symmetric(Wh0_t .+ κp .* (μw_t * μw_t' .+ Σw_t)))
            Fh = cholesky(Symmetric(Wh_post))
            μh_t = Fh \ ξh_post
            Σh_t = inv(Fh)

            δ = norm(μw_t - μw_old) + norm(μh_t - μh_old) + abs(μb_t - μb_old)
            if δ <= convert(T, 1.0e-11) * (one(T) + norm(μw_t) + norm(μh_t) + abs(μb_t))
                break
            end
        end

        q_w = MvNormalWeightedMeanPrecision(ξw_post, Ww_post)
        q_b = b_fixed ? args.m[:b] : NormalWeightedMeanPrecision(ξb0_t + ξt - κp * dot(μw_t, μh_t), wb_post)
        q_in = MvNormalWeightedMeanPrecision(ξh_post, Wh_post)
        return FactorizedCluster((:w,) => q_w, (:b,) => q_b, (:in,) => q_in)
    end,
)
