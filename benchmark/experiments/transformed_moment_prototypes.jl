# Isolated microbenchmark; no whole-model speedup is implied.
insert!(LOAD_PATH, 2, normpath(joinpath(@__DIR__, "../..")))
using DeltaMessagePassingRules, BayesBase, Distributions, BenchmarkTools, Test
import ExpectationApproximations as EA
const q = EA.pushforward(EA.Positive(), Normal(0.3, sqrt(0.5)))
const backend = EA.GaussHermite(32)
original(q) = (mean(q), var(q), entropy(q))
function cached(q)
    m, v = EA.mean_cov(backend, identity, q)
    h = entropy(q.gaussian) + EA.expectation(backend, identity, q.gaussian)
    return (m, v, h)
end
function analytic(q)
    mu, v = mean(q.gaussian), var(q.gaussian)
    return (exp(mu + v / 2), expm1(v) * exp(2mu + v), entropy(q.gaussian) + mu)
end
@test all(isapprox.(original(q), cached(q)))
@test all(isapprox.(original(q), analytic(q)))
for (name, f) in (("original", original), ("cached_backend_and_joint_moments", cached), ("analytic_lognormal_moments", analytic))
    b = @benchmark $f($q) samples = 1000 evals = 1
    println(name, " ns=", median(b).time, " bytes=", median(b).memory, " allocs=", median(b).allocs)
end
