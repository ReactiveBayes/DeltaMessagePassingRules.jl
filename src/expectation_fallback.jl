"""
    ExpectationRuleFallback()
    ExpectationRuleFallback(propagation; energy = …)

A rule fallback for universal inference. When a node has no rule for a message, a joint marginal
or an average energy, the fallback computes it from the node's log-density, using the expectation
backend of the rule context, `ctx.expectation`. An engine calls it through
MessagePassingRulesBase's `call_fallback` and `call_energy_fallback`, and only when no rule
exists.

Towards an interface of a stochastic node, the message is the expected log-density
`x ↦ E_q[log f(x, ·)]` over all other inputs, both messages and marginals, with `f` given by the
[`nodefunction`](@extref MessagePassingRulesBase.nodefunction) of the node. A point mass is
plugged in, a categorical is summed exactly, and a Gaussian is integrated by the backend. When
all other inputs are point masses, the message is the node's log-density, and its log scale is
known up to the normaliser, which a projection such as [`LaplaceForm`](@ref) computes.

For a deterministic node, such as the [`DeltaFn`](@ref) of `z := f(x, y)` without an
approximation method, the fallback gets the function from the engine's node object,
[`getnodefn`](@extref MessagePassingRulesBase.getnodefn)`(ctx.node, Target(:out))`. Towards `out`,
the message is the moment-matched pushforward of the input messages through the function: a
Gaussian, or a point mass when all inputs are point masses. Towards an input, it is the message
on `out` pulled back through the function, `x ↦ E[log m_out(f(…, x, …))]`, in expectation over
the other inputs. This is exact for a single input, and its log scale is then that of the message
on `out`, up to the normaliser.

The joint marginal of a cluster is the joint Laplace approximation of the node's log-density
times the messages of the cluster members, a Gaussian of ExponentialFamily on the real line. The
fallback reports how the approximation went with
`with_outcome(joint, (method = :joint_laplace, converged, iterations))`, which an engine passes
on to its events and which an inference report reads.

[`NodeFunctionRuleFallback`](@extref MessagePassingRulesBase.NodeFunctionRuleFallback) plugs in
the means of the inputs. This fallback keeps their spread, such as the probabilities of a
categorical and the variance of a Gaussian.

For cavity propagation, `ExpectationRuleFallback(propagation)` takes the form of the variables'
sites: a [`LaplaceForm`](@ref) (Laplace propagation), a [`MomentForm`](@ref) (expectation
propagation) or a [`NaturalGradientForm`](@ref) (natural-gradient propagation). It then sends
unprojected messages, which the sites project:

- towards `out` of a deterministic node, the pushforward of the input messages, a
  [`PushforwardMessage`](@ref);
- towards one input of a node with several random inputs, the belief-propagation message, the
  factor integrated against the messages on the other edges, a [`TiltedJointMessage`](@ref).
  Under [`NaturalGradientForm`](@ref) this handles any proper closed-form messages (including
  discrete messages such as `Bernoulli` or `Categorical` by exact summation, `Gamma`, `Beta`, and
  Gaussians) as well as improper Gaussians and raw densities; under [`LaplaceForm`](@ref) and
  [`MomentForm`](@ref) it handles Gaussian messages and discrete messages. When another input comes
  as an explicit mean-field marginal (`args.q`), the message is the expected log-density described
  above. Otherwise, if an unsupported incoming cavity message cannot be integrated under
  `propagation`, an `ArgumentError` is thrown rather than silently falling back to a mean-field
  expected log-density;
- all other messages as described above.

Without propagation as well, a message towards an input of a stochastic node whose other edges
carry an unprojected raw message, such as a product of likelihoods with no mode that
`LaplaceForm(nomode = :leave)` leaves as it is, is belief propagation's
[`TiltedJointMessage`](@ref): no point set exists for an expectation over such a message, and the
integral is taken by Laplace's method.

The free-energy term of the node is set by `energy`:

- `:cavity`, the term of expectation propagation, [`cavity_energy`](@ref). It needs the engine to
  pass the node's inbound messages as well as the marginals. This is the default for a
  `LaplaceForm` and a `MomentForm`.
- `:average`, the average energy `-E_q[log f]` under the marginals, as without propagation. This
  is the default without a form and for a `NaturalGradientForm`, whose fixed point is a
  stationary point of the free energy with these terms, and the only term it takes.

# Throws
An `ArgumentError` when the context has no expectation backend. RxInfer's fallback schemes, such
as `fallback = LocalLaplace()`, set one, and so does
`options = (context = (expectation = ExpectationApproximations.EADefault(),),)`.

See also [`LaplaceForm`](@ref), [`site`](@ref).
"""
struct ExpectationRuleFallback{P}
    propagation::P
    energy::Symbol
    function ExpectationRuleFallback(propagation::P, energy::Symbol) where {P}
        energy ∈ (:cavity, :average) || throw(ArgumentError("`energy` is `:cavity` or `:average`, got `:$(energy)`"))
        # natural-gradient sites are not projections against a cavity, which expectation
        # propagation's term needs
        propagation isa NaturalGradientForm && energy === :cavity &&
            throw(ArgumentError("a `NaturalGradientForm` has no cavity energy: its free-energy term is the average energy, `energy = :average`"))
        return new{P}(propagation, energy)
    end
end

ExpectationRuleFallback(propagation = nothing; energy::Symbol = default_energy(propagation)) = ExpectationRuleFallback(propagation, energy)

# The free-energy term of a node without rules: the average energy without sites, expectation
# propagation's under a site form, but `NaturalGradientForm`'s
default_energy(::Nothing) = :average
default_energy(propagation) = :cavity

function MessagePassingRulesBase.call_fallback(fallback::ExpectationRuleFallback, node, target::Union{Target, IndexedTarget}, algorithm, ctx, args)
    sdtype(node) isa Deterministic && return deterministic_message(node, target, ctx, args, fallback.propagation)
    return stochastic_message(node, target, ctx, args, fallback.propagation)
end

# A `DeltaFn`, compiled for its type, which Julia does not specialise on where it is passed through;
# whose inputs come as messages in order: no need to order them by name
function MessagePassingRulesBase.call_fallback(fallback::ExpectationRuleFallback, node::Type{N}, target::Union{Target, IndexedTarget}, algorithm, ctx, args) where {N <: DeltaFn}
    instance = ctx.node
    if !isnothing(instance) && isempty(rule_inputs(N, args.q))
        f = getnodefn(instance, Target(:out))
        ms = rule_inputs(N, args.m)
        target isa Target{:out} && !isempty(ms) && ordered_inputs(ms) && return pushforward_or_message(f, map(last, ms), ctx, fallback.propagation)
        target == IndexedTarget(:in, 1) && length(ms) == 1 && first(only(ms)) === :out && return single_pullback_message(f, last(only(ms)), args)
    end
    return deterministic_message(N, target, ctx, args, fallback.propagation)
end

# The backend the fallback computes its expectations with: the context's, which RxInfer sets with
# its `context` option.
function expectation_backend(ctx)
    backend = ctx.expectation
    isnothing(backend) && throw(
        ArgumentError(
            "`ExpectationRuleFallback` computes expectations with the rule context's expectation backend, and the context has none. " *
                "Give one with the context option, e.g. RxInfer's `options = (context = (expectation = ExpectationApproximations.EADefault(),),)`"
        )
    )
    return backend
end

# Under cavity propagation, a stochastic node whose other edges all come as messages (no
# mean-field marginals in `args.q`, apart from point-mass data/constants): the target's message is
# belief propagation's, the factor integrated against those messages (`TiltedJointMessage`). If an
# incoming cavity message is not supported by `propagation`, throw rather than silently falling
# back to a mean-field expected log-density over a cavity message.
function tilted_joint_message(node, target, ctx, args, propagation)
    isnothing(propagation) && return nothing
    # a marginal of another cluster is an explicit mean-field input, unless it is a point mass,
    # data or a constant, which is plugged in either way
    marginals = rule_inputs(node, args.q)
    all(input -> last(input) isa PointMass, marginals) || return nothing
    if !(target isa Target) || !isempty(interface_groups(node))
        messages = rule_inputs(node, args.m)
        any(input -> !(last(input) isa PointMass), messages) &&
            throw_unsupported_propagation_inputs(propagation, node, target, map(first, messages), map(last, messages))
        return nothing
    end
    messages = Dict((rule_inputs(node, args.m)..., marginals...))
    names, name = Tuple(interfaces(node)), target_edge(target)
    all(other -> other === name || haskey(messages, other), names) || return nothing
    inputs = map(other -> other === name ? nothing : messages[other], names)
    any(input -> !isnothing(input) && !(input isa PointMass), inputs) || return nothing
    joint_inputs_message(propagation, inputs) &&
        return finite_discrete_outbound(node, target, inputs, TiltedJointMessage(nodefunction(node), nothing, inputs, names, findfirst(isequal(name), names), expectation_backend(ctx)))
    throw_unsupported_propagation_inputs(propagation, node, target, names, inputs)
end

# For a finite discrete distribution node towards `out`, the belief-propagation message is a
# finite discrete distribution itself: evaluate `TiltedJointMessage` on its support directly so
# downstream variables never try to run continuous variational/Laplace optimisation on it.
finite_discrete_outbound(node, target, inputs, message) = message
function finite_discrete_outbound(node::Type{<:DiscreteUnivariateDistribution}, ::Target{:out}, inputs, message)
    isempty(interface_groups(node)) || return message
    parameters = inputs[2:end]
    all(input -> !isnothing(input) && is_closed_form(input) && is_proper_message(input), parameters) || return message
    distribution = try
        node(map(mean, parameters)...)
    catch error
        error isa Union{MethodError, DomainError, ArgumentError} || rethrow()
        return message
    end
    sup = try
        finite_support(distribution)
    catch error
        error isa MethodError || rethrow()
        return message
    end
    isnothing(sup) && return message
    return discrete_form(message, sup).distribution
end

# Without propagation, a stochastic node one of whose other edges carries an unprojected raw
# message, such as a product of likelihoods with no mode that `LaplaceForm(nomode = :leave)`
# leaves as it is: an expectation over that message needs a point set it does not have, so the
# target's message is belief propagation's, the factor integrated against the other edges'
# messages, a `TiltedJointMessage`, whose log-density takes the integral by Laplace's method.
# Otherwise `nothing`.
function raw_input_message(node, target, ctx, args)
    (target isa Target && isempty(interface_groups(node))) || return nothing
    messages = rule_inputs(node, args.m)
    any(input -> !is_closed_form(last(input)), messages) || return nothing
    marginals = rule_inputs(node, args.q)
    all(input -> last(input) isa PointMass, marginals) || return nothing
    inputs_by_name = Dict((messages..., marginals...))
    names, name = Tuple(interfaces(node)), target_edge(target)
    all(other -> other === name || haskey(inputs_by_name, other), names) || return nothing
    inputs = map(other -> other === name ? nothing : inputs_by_name[other], names)
    return TiltedJointMessage(nodefunction(node), nothing, inputs, names, findfirst(isequal(name), names), expectation_backend(ctx))
end

# Laplace and Moment cavity propagation project a joint Gaussian over the target and any
# Gaussian other edges, or marginalise purely discrete other edges by exact summation in `logpdf`.
# `NaturalGradientForm` adds its own method in `natural_gradient_form.jl` for any proper closed-form
# message.
joint_inputs_message(::Any, inputs) =
    any(input -> !isnothing(input) && !(input isa PointMass), inputs) && (
        all(input -> isnothing(input) || input isa Union{PointMass, GaussianMessage}, inputs) ||
        all(input -> isnothing(input) || input isa PointMass || (input isa DiscreteDistribution && is_closed_form(input) && is_proper_message(input)), inputs)
    )

propagation_fallback_hint(::Any) =
    "Declare an explicit mean-field factorization in `@constraints` for this node, or use `NaturalGradientPropagation()`."

function throw_unsupported_propagation_inputs(propagation, node, target, names, inputs)
    bad = ["`$(n)::$(typeof(v))`" for (n, v) in zip(names, inputs) if !isnothing(v) && !(v isa PointMass)]
    throw(
        ArgumentError(
            "`ExpectationRuleFallback($(nameof(typeof(propagation))))` cannot compute a belief-propagation message for `$(node)` towards `$(target)` " *
                "with incoming message(s) $(join(bad, ", ")) — refusing to fall back silently to a mean-field expected log-density. " *
                propagation_fallback_hint(propagation)
        )
    )
end

# The message towards `target`: the node's log-density with the target free, in expectation over
# every other input
function stochastic_message(node, target, ctx, args, propagation = nothing)
    applicable(nodefunction, node) || return nothing
    joint = tilted_joint_message(node, target, ctx, args, propagation)
    isnothing(joint) || return joint
    raw = raw_input_message(node, target, ctx, args)
    isnothing(raw) || return raw
    inputs = (rule_inputs(node, args.m)..., rule_inputs(node, args.q)...)
    slots = interface_slots(node, map(first, inputs), target)
    isnothing(slots) && return nothing
    values = map(last, inputs)
    prepared = prepare_expectation(expectation_backend(ctx), FactorizedJoint(values))
    density = ExpectedLogDensity(nodefunction(node), prepared, slots)
    message = outbound_density(node, target, inputs, density)
    all(value -> value isa PointMass, values) || return message
    # every other input a point mass: the node's log-density itself, normaliser unknown
    return with_logscale(message, UndefinedLogScale(:unnormalised_product, 0.0))
end

"""
    ExpectedLogDensity(f, prepared, slots)

The callable `x ↦ E[f(; …)]`: the keyword log-density `f` of a node, in expectation over its
inputs, evaluated at `x` for the target. `prepared` is the prepared expectation over the inputs,
or `nothing` when there are none. `slots` maps each keyword argument of `f` to the source of its
value: the position of an input in the prepared expectation, `Free()` for the target, or a tuple
of these for a group.
"""
struct ExpectedLogDensity{N, S, F, P}
    f::F
    prepared::P
end

ExpectedLogDensity(f::F, prepared::P, slots::NamedTuple{N, S}) where {F, P, N, S} = ExpectedLogDensity{N, slots, F, P}(f, prepared)

(density::ExpectedLogDensity{N, S})(x) where {N, S} = expectation(density.prepared, NodeIntegrand{N, S}(density.f, x))
# no input to take the expectation over
(density::ExpectedLogDensity{N, S, F, Nothing})(x) where {N, S, F} = NodeIntegrand{N, S}(density.f, x)(())

# The slot of the target in a node's keyword arguments, filled by the point evaluated, `Free()`,
# or by its `I`-th component, `Free{I}()`, for a joint; and the `J`-th member of the `I`-th input,
# a joint, `Component{I, J}()`
struct Free{I} end
Free() = Free{0}()
struct Component{I, J} end

# The node's log-density at the inputs `v`, a tuple, and the target `x`
struct NodeIntegrand{N, S, F, X}
    f::F
    x::X
end

NodeIntegrand{N, S}(f::F, x::X) where {N, S, F, X} = NodeIntegrand{N, S, F, X}(f, x)

(integrand::NodeIntegrand{N, S})(v) where {N, S} = integrand.f(; map(slot -> fill_slot(slot, v, integrand.x), S)...)

fill_slot(slot::Int, v, x) = v[slot]
fill_slot(::Free{0}, v, x) = x
fill_slot(::Free{I}, v, x) where {I} = x[I]
fill_slot(::Component{I, J}, v, x) where {I, J} = v[I][J]
fill_slot(slots::Tuple, v, x) = map(slot -> fill_slot(slot, v, x), slots)

# Where each keyword of the node's log-density comes from, given the keys of the inputs and the
# target, or `nothing` when an interface has no input or an input is a joint
function interface_slots(node, keys, target)
    position(key) = findfirst(isequal(key), keys)
    groups = interface_groups(node)
    names = interfaces(node)
    slots = map(names) do name
        if name in groups
            members = sort!([key[2] for key in keys if key isa Tuple{Symbol, Integer} && key[1] === name])
            target isa IndexedTarget && target_edge(target) === name && push!(members, target_index(target))
            isempty(members) && return nothing
            sort!(members)
            members == 1:length(members) || return nothing
            return Tuple(target isa IndexedTarget && target_edge(target) === name && k == target_index(target) ? Free() : position((name, k)) for k in members)
        end
        target isa Target && target_edge(target) === name && return Free()
        return position(name)
    end
    any(isnothing, slots) && return nothing
    # every input is used: none is a joint, none is left over
    count(slot -> slot isa Int, flatten_slots(slots)) == length(keys) || return nothing
    return NamedTuple{Tuple(names)}(slots)
end

flatten_slots(slots::Tuple) = foldl((acc, slot) -> (acc..., flatten_slots(slot)...), slots; init = ())
flatten_slots(slot) = (slot,)

# The message as a density: with the support of the node's distribution towards `out`, read where
# the node is a distribution of the inputs' means that says its support; an unnormalised
# log-density supported
# everywhere otherwise, whose domain a product takes from its other factors
function outbound_density(node, target, inputs, density)
    domain = outbound_domain(node, target, inputs)
    isnothing(domain) && return NodeFunctionLogPdf(density)
    return ContinuousUnivariateLogPdf(domain, density)
end

outbound_domain(node, target, inputs) = nothing

function outbound_domain(node::Type{<:ContinuousUnivariateDistribution}, ::Target{:out}, inputs)
    isempty(interface_groups(node)) || return nothing
    values = Dict(inputs)
    parameters = Iterators.drop(interfaces(node), 1)
    all(name -> haskey(values, name), parameters) || return nothing
    distribution = node(map(name -> mean(values[name]), Tuple(parameters))...)
    # the support is information a distribution may not give: Distributions has no default
    lower, upper = try
        minimum(distribution), maximum(distribution)
    catch error
        error isa MethodError || rethrow()
        return nothing
    end
    return DomainSets.Interval(lower, upper)
end

# A deterministic node's messages, through its function of the inputs in order: towards `out` the
# moment-matched pushforward of the inputs, towards an input the message on `out` pulled back.
# Under cavity propagation, towards `out` the pushforward unprojected, whose site the output's
# variable computes against its cavity.
function deterministic_message(node, target, ctx, args, propagation = nothing)
    instance = ctx.node
    isnothing(instance) && return nothing
    f = getnodefn(instance, Target(:out))
    inputs = (rule_inputs(node, args.m)..., rule_inputs(node, args.q)...)
    order = input_order(node, map(first, inputs), target)
    isnothing(order) && return nothing
    values = Dict(inputs)
    target isa Target{:out} && return pushforward_or_message(f, Tuple(map(key -> values[key], order)), ctx, propagation)
    haskey(values, :out) || return nothing
    return pullback_message(node, f, values[:out], order, target, values, ctx, args, propagation)
end

# The inputs of a `DeltaFn` named `(:in, 1)`, `(:in, 2)`, … in that order
ordered_inputs(ms::Tuple) = all(i -> first(ms[i]) == (:in, i), eachindex(ms))

# Towards `out`: the moment-matched pushforward, or under cavity propagation the pushforward itself
function pushforward_or_message(f, inputs::Tuple, ctx, propagation)
    (isnothing(propagation) || all(input -> input isa PointMass, inputs)) && return pushforward_message(f, inputs, ctx)
    return PushforwardMessage(f, inputs, expectation_backend(ctx))
end

function pushforward_message(f, inputs, ctx)
    all(input -> input isa PointMass, inputs) && return with_logscale(PointMass(f(map(mean, inputs)...)), 0.0)
    m, V = EA.mean_cov(expectation_backend(ctx), x -> f(x...), FactorizedJoint(inputs))
    return m isa Real ? NormalMeanVariance(m, V) : MvNormalMeanCovariance(m, V)
end

function pullback_message(node, f, outbound, order, target, values, ctx, args, propagation = nothing)
    k = findfirst(isequal(target_key(target)), order)
    others = Tuple(key for key in order if key != target_key(target))
    isempty(others) && return single_pullback_message(f, outbound, args)
    # under cavity propagation, belief propagation's message, the factor integrated against the
    # other inputs' messages (unless an explicit mean-field marginal was provided in `args.q`)
    if !isnothing(propagation)
        marginals = rule_inputs(node, args.q)
        if all(input -> last(input) isa PointMass, marginals)
            inputs = map(key -> key == target_key(target) ? nothing : values[key], Tuple(order))
            if any(input -> !isnothing(input) && !(input isa PointMass), inputs)
                joint_inputs_message(propagation, inputs) &&
                    return TiltedJointMessage(f, outbound, inputs, nothing, k, expectation_backend(ctx))
                throw_unsupported_propagation_inputs(propagation, node, target, Tuple(order), inputs)
            end
        end
    end
    prepared = prepare_expectation(expectation_backend(ctx), FactorizedJoint(map(key -> values[key], others)))
    return NodeFunctionLogPdf(ExpectedPullBack(f, outbound, prepared, Val(k)))
end

# Towards the only input: the message on out pulled back through `f`
function single_pullback_message(f, outbound, args)
    density = NodeFunctionLogPdf(PulledBack(f, outbound))
    logscale = outbound_logscale(args)
    isnothing(logscale) && return density
    # the message on out at f(x): its log scale, and a normaliser in x that is unknown; a
    # message in weighted-mean form enters as its kernel, which lacks its own normaliser
    return with_logscale(density, isdefined_logscale(logscale) ? UndefinedLogScale(:unnormalised_product, logscale + kernel_correction(outbound)) : logscale)
end

# The log scale of the message on out, where the engine tracks log scales
outbound_logscale(args) = isnothing(args.logscale) ? nothing : args.logscale.m[:out]

# `x ↦ log m_out(f(x))`, for a single input
struct PulledBack{F, M}
    f::F
    outbound::M
end

(pulled::PulledBack)(x) = message_logdensity(pulled.outbound, pulled.f(x))

# `x ↦ E[log m_out(f(…, x, …))]` over the other inputs, `x` the `K`-th
struct ExpectedPullBack{K, F, M, P}
    f::F
    outbound::M
    prepared::P
end

ExpectedPullBack(f::F, outbound::M, prepared::P, ::Val{K}) where {K, F, M, P} = ExpectedPullBack{K, F, M, P}(f, outbound, prepared)

(pulled::ExpectedPullBack{K})(x) where {K} = expectation(pulled.prepared, others -> message_logdensity(pulled.outbound, pulled.f(insert_at(others, K, x)...)))

insert_at(others::Tuple, k, x) = (others[1:(k - 1)]..., x, others[k:end]...)

# The inputs of a deterministic node in its function's order, the target among them: the
# interfaces after `out`, a group by its members' indices
function input_order(node, keys, target = nothing)
    all_keys = isnothing(target) ? keys : (keys..., target_key(target))
    order = Any[]
    for name in Iterators.drop(interfaces(node), 1)
        if name in interface_groups(node)
            members = sort!([key[2] for key in all_keys if key isa Tuple{Symbol, Integer} && key[1] === name])
            append!(order, [(name, k) for k in members])
        else
            name in all_keys || return nothing
            push!(order, name)
        end
    end
    return Tuple(order)
end

target_key(::Target{E}) where {E} = E
target_key(target::IndexedTarget) = (target_edge(target), target_index(target))
