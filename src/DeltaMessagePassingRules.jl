"""
    DeltaMessagePassingRules

The Delta node, `out = f(in₁, …, inₙ)` for a deterministic function `f`, and its rules, written
with MessagePassingRulesBase. The function is arbitrary, so the rules approximate: they push the
messages through `f` by an approximation method, which the node's algorithm names.

- [`DeltaFn`](@ref): the node, with interfaces `out` and the group `in`;
- [`DetLinear`](@ref): the deterministic bilinear affine node `out = dot(w, in) + b` for
  multivariate Gaussian weights and inputs (or an observed `PointMass` input);
- [`DeltaApproximation`](@ref): its algorithm, which a model must give, holding the method and
  an optional known inverse of `f`;
- the Gaussian methods [`Unscented`](@extref ExpectationApproximations.MPRACompat.Unscented) and
  [`Linearization`](@extref ExpectationApproximations.MPRACompat.Linearization), from
  MessagePassingRulesApproximations, for normal messages;
- [`CVIProjection`](@ref), sampling and projection onto an exponential family, for messages of
  other families. Its rules are in a package extension, loaded with
  `using ExponentialFamilyProjection`.

The node's function and its static inputs belong to the engine's node object: a rule reaches the
function as [`getnodefn`](@extref MessagePassingRulesBase.getnodefn)`(ctx.node, Target(:out))`,
with any input connected to a constant or to data already folded in. A known inverse belongs to
the algorithm, so a rule towards an input with one needs no node.

# Examples

The message towards the input of `out = 2in + 1` through its known inverse, by linearization:

```jldoctest
julia> algorithm = DeltaApproximation(method = Linearization(), inverse = y -> (y - 1) / 2);

julia> result = @call_message_update_rule(
           node = DeltaFn, target = (:in, 1), algorithm = algorithm,
           m = (out = NormalMeanVariance(3.0, 2.0), in = (nothing,)),
       );

julia> all(mean_var(getresult(result)) .≈ (1.0, 0.5))
true
```
"""
module DeltaMessagePassingRules

using MessagePassingRulesBase, BayesBase, ExponentialFamily, Distributions
using MessagePassingRulesBase: AbstractAlgorithm, DefaultAlgorithm, Target, getnodefn, with_outcome, FactorizedCluster, RuleArgs, RuleNotFound, find_message_rule, message_passing_rule, getresult
using MessagePassingRulesApproximations: MessagePassingRulesApproximations, Unscented, Linearization, unscented_statistics, smoothRTS
using MessagePassingRulesBase: IndexedTarget, ClusterTarget, cluster_members, NodeFunctionLogPdf, nodefunction, rule_inputs, interfaces, interface_groups, sdtype, target_edge, target_index
using BayesBase: FactorizedJoint, expectation, prepare_expectation
using ExpectationApproximations: ExpectationApproximations
using DomainSets: DomainSets
using LinearAlgebra: LinearAlgebra, Symmetric, cholesky, dot, isposdef, issuccess, logdet, norm, tr
using ForwardDiff: ForwardDiff
using InverseFunctions: InverseFunctions
using StaticArrays: SVector
using Compat: @compat

export DeltaFn, DeltaApproximation, is_delta_node_compatible, DetLinear
export CVIProjection, CVISamplingStrategy, FullSampling, MeanBased, ProposalDistributionContainer

const EA = ExpectationApproximations

# The default quadrature rules are independent of a message. Keep their nodes and weights once;
# a backend supplied by the caller still takes precedence.
const DEFAULT_EXPECTATION_BACKEND = EA.EADefault()

include("node.jl")
include("approximate.jl")
include("rules/gaussian.jl")
include("detlinear.jl")
include("cvi_projection.jl")
include("expectation_fallback.jl")
include("expectation_joint.jl")
include("laplace_form.jl")
include("variational_form.jl")
include("moment_form.jl")
include("cavity.jl")
include("natural_gradient_form.jl")


# Universal inference: public, not exported
@compat public ExpectationRuleFallback, LaplaceForm, laplace_form, VariationalForm, variational_form, MomentForm, moment_form, NaturalGradientForm, natural_gradient_target, closed_form_integrand, closed_form_target, site, cavity_energy, PushforwardMessage, TiltedJointMessage, same_message, same_density
@compat public is_closed_form, GaussianMessage, family_parameters, family_site, weighted_mean_precision

end
