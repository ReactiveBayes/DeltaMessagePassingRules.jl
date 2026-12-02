# Isolated research prototypes; run in a fresh Julia process with BenchmarkTools available.
# This replaces EA methods in memory to measure one change at a time. It does not install them.
# The analytic product solver is a representative-case prototype, not a production solver:
# convergence reporting, extreme parameters, and fallback behavior need further validation.
# These kernels are not used by the Doctor Visits hot path after the exact exp(Normal) fix.

insert!(LOAD_PATH, 2, normpath(joinpath(@__DIR__, "../..")))
using DeltaMessagePassingRules, BayesBase, Distributions, ExponentialFamily, BenchmarkTools, ForwardDiff, LinearAlgebra, Test
import ExpectationApproximations as EA
const D = DeltaMessagePassingRules
# Analytic variational objective for LogNormal(mu, sqrt(v0)) * Gamma(a, 1/b).
function exact_product_parameters(mu, v0, a, b)
    tau = inv(v0)
    # Solve in log(r), where r = b * exp(m + v/2), using a monotone equation.
    c = log(b) + mu + v0 * (a - 1)
    h(t) = t + v0 * exp(t) - 0.5 / (tau + exp(t)) - c
    lo = min(c, log(tau)) - 2
    hi = max(c, log(tau)) + 2
    width = 2.0
    while h(lo) > 0
        lo -= width
        width *= 2
    end
    width = 2.0
    while h(hi) < 0
        hi += width
        width *= 2
    end
    t = (lo + hi) / 2
    steps = 0
    for k in 1:100
        steps = k
        r = exp(t)
        ht = h(t)
        ht < 0 ? (lo = t) : (hi = t)
        derivative = 1 + v0 * r + 0.5 * r / (tau + r)^2
        candidate = t - ht / derivative
        lo < candidate < hi || (candidate = (lo + hi) / 2)
        if abs(candidate - t) < 1.0e-12 * (1 + abs(t)) || abs(ht) < 1.0e-12
            break
        end
        t = candidate
    end
    r = exp(t)
    return (; m = mu + v0 * (a - 1 - r), v = inv(tau + r), steps)
end

const q = D.PushforwardMessage(exp, (NormalMeanVariance(0.3, 0.5),))
const gamma = Gamma(11.0, 0.25)
const product = ProductOf(q, gamma)
const form = D.VariationalForm()
function analytic_projection(mu, v0, gamma)
    a, b = shape(gamma), inv(scale(gamma))
    p = exact_product_parameters(mu, v0, a, b)
    m, v = p.m, p.v
    r = b * exp(m + v / 2)
    logZ = (1 + log(v / v0) - ((m - mu)^2 + v) / v0) / 2 + (a - 1) * m - r + logpdf(gamma, 1.0) + b
    return (; distribution = EA.pushforward(EA.Positive(), Normal(m, sqrt(v))), logZ, mode = exp(m), iterations = p.steps, converged = true)
end
report(name, b) = println(name, " ns=", median(b).time, " bytes=", median(b).memory, " allocs=", median(b).allocs)
base = D.variational_form(form, product)
analytic = analytic_projection(0.3, 0.5, gamma)
@test mean(base.distribution.gaussian) ≈ mean(analytic.distribution.gaussian)
@test var(base.distribution.gaussian) ≈ var(analytic.distribution.gaussian)
@test base.logZ ≈ analytic.logZ
report("generic_product", @benchmark D.variational_form($form, $product) samples = 1000 evals = 1)
report("analytic_product", @benchmark analytic_projection(0.3, 0.5, $gamma) samples = 1000 evals = 1)

const backend = EA.GaussHermite(16)
logp(x) = -(x - 0.3)^2 / 1.0 + 10 * x - 4 * exp(x)
original = EA.gaussian_variational(logp, 0.3; backend)
report("generic_vi", @benchmark EA.gaussian_variational(logp, 0.3; backend = $backend) samples = 1000 evals = 1)
# The production EA function is copied here so only one derivative implementation changes.
source = read(joinpath(dirname(pathof(EA)), "projections/laplace.jl"), String)
a = findfirst("function laplace(logp::L, x0::AbstractVector", source).start
b = findnext("\n\"\"\"", source, a).start
method = source[a:prevind(source, b)]
method = replace(method, "    fx = start(logp, x)" => "    fx = start(logp, x)\n    result = ForwardDiff.DiffResults.HessianResult(x)\n    config = ForwardDiff.HessianConfig(logp, result, x)")
method = replace(method, "        g, H = ForwardDiff.gradient(logp, x), ForwardDiff.hessian(logp, x)" => "        ForwardDiff.hessian!(result, logp, x, config)\n        g, H = ForwardDiff.DiffResults.gradient(result), ForwardDiff.DiffResults.hessian(result)")
Base.include_string(EA, method, "combined_hessian.jl")
combined = EA.gaussian_variational(logp, 0.3; backend)
@test mean(original.distribution) ≈ mean(combined.distribution)
@test var(original.distribution) ≈ var(combined.distribution)
@test original.logZ ≈ combined.logZ
report("combined_hessian_vi", @benchmark EA.gaussian_variational(logp, 0.3; backend = $backend) samples = 1000 evals = 1)
# A Gaussian backend's standard points can be read directly, without rebuilding a point set.
@eval EA standard_points(backend::GaussHermite, q::Normal) = zip(backend.nodes, backend.weights)
report("combined_and_points_vi", @benchmark EA.gaussian_variational(logp, 0.3; backend = $backend) samples = 1000 evals = 1)
function warm_vi(logp, initial, backend)
    points = EA.standard_points(backend, Normal())
    bound(theta) = sum(w * logp(theta[1] + exp(theta[2]) * z) for (z, w) in points) + theta[2] + (log(2pi) + 1) / 2
    result = EA.maximise_bound(bound, [mean(initial), log(std(initial))], 1.0e-10, 100)
    return (; m = result.mode[1], v = exp(2 * result.mode[2]), logZ = result.value)
end
warm = warm_vi(logp, original.distribution, backend)
@test warm.m ≈ mean(original.distribution)
@test warm.v ≈ var(original.distribution)
@test warm.logZ ≈ original.logZ
report("same_density_warm_start", @benchmark warm_vi(logp, $(original.distribution), $backend) samples = 1000 evals = 1)
