# Paired whole-model precision-solve experiment. Run in a fresh process in the example's
# environment, with DoctorVisits.csv and an output .bin as arguments. A single compiled
# method branches on a Ref so both paths can be timed without method-redefinition effects.
# Timing still includes graph construction and GC and varies between repeated runs.

include("doctor_visits.jl")
using Serialization, Test, Statistics
const SMP = RxInfer.StandardMessagePassingRules
@eval SMP const USE_PRECISION_SOLVE = Ref(false)
@eval SMP function dot_forward(a::AbstractVector, q::MvNormalWeightedMeanPrecision)
    if USE_PRECISION_SOLVE[]
        solved = fastcholesky(invcov(q)) \ a
        return NormalMeanVariance(dot(solved, weightedmean(q)), dot(a, solved))
    end
    m, V = mean_cov(q)
    return NormalMeanVariance(dot(a, m), dot(a, V, a))
end
for flag in (false, true)
    SMP.USE_PRECISION_SOLVE[] = flag
    fit(20, 3)
    fit(N, 2)
end
reference = Dict()
results = []
for (iterations, flags) in ((10, (false, true, true, false, false, true, true, false)), (30, (false, true, true, false)))
    for flag in flags
        SMP.USE_PRECISION_SOLVE[] = flag
        GC.gc()
        run = @timed fit(N, iterations)
        q = run.value.posteriors[:β]
        v = (; m = mean(q), V = cov(q), zm = mean.(run.value.posteriors[:z]), zv = var.(run.value.posteriors[:z]))
        ref = get!(reference, iterations, v)
        for key in keys(v)
            @test getproperty(v, key) ≈ getproperty(ref, key)
        end
        result = (; solve = flag, iterations, time = run.time, bytes = run.bytes, mean_diff = maximum(abs, v.m - ref.m), cov_diff = maximum(abs, v.V - ref.V), zmean_diff = maximum(abs, v.zm - ref.zm), zvar_diff = maximum(abs, v.zv - ref.zv))
        push!(results, result)
        println(result);flush(stdout)
    end
end
serialize(ARGS[2], results)
