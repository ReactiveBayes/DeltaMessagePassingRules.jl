# Benchmarks of DeltaMessagePassingRules, run with `make benchmark`, or compared with a branch
# with `make benchmark-compare branch=main`.
using DeltaMessagePassingRules
using BayesBase
using BenchmarkTools
using Distributions
using ExponentialFamily
using LinearAlgebra
using LogExpFunctions: logistic
import DeltaMessagePassingRules: PushforwardMessage, VariationalForm, variational_form, NaturalGradientForm, site

const EA = DeltaMessagePassingRules.EA

const SUITE = BenchmarkGroup()

# The density of a pushforward, which the projection of a cavity it is a factor of evaluates
# thousands of times: through `exp` and `logistic`, which have known inverses, through `1/x`, which
# is inverted by bisection, and through `abs2`, which is not monotone, as a moment-matched Gaussian
const input = NormalMeanVariance(0.3, 0.5)
const lognormal = PushforwardMessage(exp, (input,))
const logitnormal = PushforwardMessage(logistic, (input,))
const reciprocal = PushforwardMessage(x -> 1 / x, (GammaShapeRate(3.0, 2.0),))
const square = PushforwardMessage(abs2, (input,))
SUITE["pushforward"]["logpdf, exp"] = @benchmarkable logpdf($lognormal, 1.7)
SUITE["pushforward"]["logpdf, logistic"] = @benchmarkable logpdf($logitnormal, 0.6)
SUITE["pushforward"]["logpdf, 1/x"] = @benchmarkable logpdf($reciprocal, 0.8)
SUITE["pushforward"]["logpdf, abs2"] = @benchmarkable logpdf($square, 0.8)

# Making a message, which prepares its density
SUITE["pushforward"]["make, exp"] = @benchmarkable PushforwardMessage(exp, $((input,)))
SUITE["pushforward"]["domain, exp"] = @benchmarkable EA.domain($lognormal)
SUITE["pushforward"]["domain, abs2"] = @benchmarkable EA.domain($square)
SUITE["pushforward"]["make and domain, exp"] = @benchmarkable EA.domain(PushforwardMessage(exp, $((input,))))

# The projection of a cavity that is a pushforward, as for `λ := exp(z)` under
# `NaturalGradientPropagation()`, which projects one per observation and iteration
const form = VariationalForm()
SUITE["projection"]["variational, exp"] = @benchmarkable variational_form($form, $lognormal)
SUITE["projection"]["variational, logistic"] = @benchmarkable variational_form($form, $logitnormal)
# as the engine meets them: a new message each time, which prepares its density when it is made
SUITE["projection"]["variational, new message, exp"] = @benchmarkable variational_form($form, PushforwardMessage(exp, $((input,))))

const lognormal_gamma = ProductOf(lognormal, GammaShapeRate(11.0, 4.0))
const explicit_backend_form = VariationalForm(backend = EA.EADefault())
SUITE["projection"]["variational, exp times Gamma"] = @benchmarkable variational_form($form, $lognormal_gamma)
SUITE["projection"]["variational, supplied backend"] = @benchmarkable variational_form($explicit_backend_form, $lognormal_gamma)

const gaussian_site = MvNormalWeightedMeanPrecision(ones(13), Matrix{Float64}(I, 13, 13))
const gaussian_cavity = MvNormalMeanCovariance(zeros(13), Matrix{Float64}(I, 13, 13))
const site_form = NaturalGradientForm()
SUITE["site"]["closed Gaussian, 13 dimensions"] = @benchmarkable site($site_form, $gaussian_site, $gaussian_cavity)
