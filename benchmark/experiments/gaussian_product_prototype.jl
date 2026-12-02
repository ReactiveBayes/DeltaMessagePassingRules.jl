# Isolated microbenchmark; no whole-model speedup is implied.
insert!(LOAD_PATH, 2, normpath(joinpath(@__DIR__, "../..")))
using ExponentialFamily, BayesBase, LinearAlgebra, BenchmarkTools, Test
const a = MvNormalWeightedMeanPrecision(ones(13), Matrix{Float64}(I, 13, 13))
const b = MvNormalWeightedMeanPrecision(fill(2.0, 13), 2 * Matrix{Float64}(I, 13, 13))
const out_x = zeros(13)
const out_W = zeros(13, 13)
function product!(xi, W, left, right)
    xil, Wl = weightedmean_precision(left)
    xir, Wr = weightedmean_precision(right)
    xi .= xil .+ xir
    W .= Wl .+ Wr
    return MvNormalWeightedMeanPrecision(xi, W)
end
reference = prod(GenericProd(), a, b)
@test weightedmean(product!(out_x, out_W, a, b)) == weightedmean(reference)
@test precision(product!(out_x, out_W, a, b)) == precision(reference)
for (name, trial) in (("allocating", @benchmark prod(GenericProd(), $a, $b) samples = 1000 evals = 1), ("owned_buffer", @benchmark product!($out_x, $out_W, $a, $b) samples = 1000 evals = 1))
    println(name, " ns=", median(trial).time, " bytes=", median(trial).memory, " allocs=", median(trial).allocs)
end
# Ownership is required: retaining either output while reusing these buffers aliases it.
