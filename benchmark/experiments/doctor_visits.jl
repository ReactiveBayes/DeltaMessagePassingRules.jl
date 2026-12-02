# Whole-model benchmark for the Doctor Visits example (5,190 observations, 13 coefficients).
# Use the example's pinned environment, with DMPR developed at the checkout being measured:
# julia --project=/path/to/example benchmark/experiments/doctor_visits.jl DoctorVisits.csv results.bin
# CFE must be available in that environment. Includes graph construction, excludes startup and
# warmup. Keeps beta and z, with report=false. The serialized results retain posterior arrays
# so different runs can be checked for numerical agreement, not only speed.

using RxInfer, BayesBase, Distributions, LinearAlgebra, ClosedFormExpectations, Serialization
import ExpectationApproximations as EA
const DMPR = RxInfer.DeltaMessagePassingRules
const RMP = RxInfer.ReactiveMP
data_file = ARGS[1]

lines = readlines(data_file)
header = split(first(lines), ",")
column(name) = findfirst(==(name), header)
records = [split(line, ",") for line in lines[2:end]]
number(row, name) = parse(Float64, row[column(name)])
indicator(row, name, level) = row[column(name)] == level ? 1.0 : 0.0

names = ["intercept", "female", "age", "age²", "income", "illness", "reduced", "health", "private", "freepoor", "freerepat", "nchronic", "lchronic"]
X = map(records) do row
    age = number(row, "age")
    [
        1.0, indicator(row, "gender", "female"), age, age^2, number(row, "income"), number(row, "illness"),
        number(row, "reduced"), number(row, "health"), indicator(row, "private", "yes"), indicator(row, "freepoor", "yes"),
        indicator(row, "freerepat", "yes"), indicator(row, "nchronic", "yes"), indicator(row, "lchronic", "yes"),
    ]
end
y = [round(Int, number(row, "visits")) for row in records]
N, d = length(y), length(names)
@assert N == 5190 && d == 13 && extrema(x -> x[3], X) == (0.19, 0.72)
@model function doctor_visits(y, X, d)
    β ~ MvNormalMeanCovariance(zeros(d), diageye(d))
    for i in eachindex(y)
        z[i] := dot(X[i], β)
        λ[i] := exp(z[i])
        y[i] ~ Poisson(λ[i])
    end
end

function fit(n, iterations; report = false, lambda = false, kwargs...)
    vars = lambda ? (β = KeepLast(), z = KeepLast(), λ = KeepLast()) : (β = KeepLast(), z = KeepLast())
    return infer(
        model = doctor_visits(X = X[1:n], d = d), data = (y = y[1:n],),
        initialization = @initialization(
            begin
                μ(z) = NormalMeanVariance.(log.(y[1:n] .+ 1), 1.0)
            end
        ),
        iterations = iterations, fallback = NaturalGradientPropagation(), returnvars = vars,
        report = report, kwargs...
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    for package in (RxInfer, RMP, DMPR, EA, ClosedFormExpectations)
        println("PACKAGE ", nameof(package), " ", Base.pkgversion(package), " ", pathof(package))
    end
    println("JULIA ", VERSION, " THREADS ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads())
    fit(20, 3)
    fit(N, 1)
    results = []
    for iterations in (10, 10, 30)
        GC.gc()
        run = @timed fit(N, iterations)
        posterior = run.value.posteriors[:β]
        result = (;
            iterations, time = run.time, bytes = run.bytes, gctime = run.gctime,
            m = mean(posterior), V = cov(posterior),
            zm = mean.(run.value.posteriors[:z]), zv = var.(run.value.posteriors[:z]),
        )
        push!(results, result)
        println((; iterations, time = run.time, bytes = run.bytes, gctime = run.gctime))
        flush(stdout)
    end
    serialize(ARGS[2], results)
end
