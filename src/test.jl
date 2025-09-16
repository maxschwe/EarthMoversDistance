using Random
using Plots
using CUDA
using BenchmarkTools


include("helpers.jl")
include("earth_movers_distance.jl")

STARTING_POINT_INDEX = 1000
POINT_COUNT = 2000

set1 = load_csv_file("Daten/ground_truth_6.csv", STARTING_POINT_INDEX, POINT_COUNT)
set1 = set1[:, 1:2]  # Removes the first column (index)

# compare set with noise
# noise = (rand(Float32, size(set1)) .- 0.5) ./ 10
# set2 = set1 + noise

# only randomly shuffled => 0 cost
# set2 = set1[randperm(size(set1, 1)), :]

# different set
set2 = load_csv_file("Daten/predictions_6.csv", STARTING_POINT_INDEX, POINT_COUNT)
set2 = set2[:, 1:2]  # Remove the first column (index)

# Compute EMD on GPU and CPU
assignment_gpu, cost_gpu = emd_gpu(set1, set2)
println("Cost GPU: $cost_gpu\nMatching GPU: $assignment_gpu")
println("---------------------------------------------------------")
assignment_cpu, cost_cpu = emd_cpu(set1, set2)
println("Cost CPU: $cost_cpu\nMatching CPU: $assignment_cpu")

@assert cost_cpu == cost_gpu

# Plotting the sets
scatter(set1[:, 1], set1[:, 2], color=:blue, label="Set 1")
scatter!(set2[:, 1], set2[:, 2], color=:red, label="Set 2")

# Draws lines between matched points
for i in eachindex(assignment_gpu)
    x = [set1[assignment_gpu[i], 1], set2[i, 1]]
    y = [set1[assignment_gpu[i], 2], set2[i, 2]]
    plot!(x, y, color=:gray, lw=1, label=false)
end
plot!()

# Profiling
CUDA.@profile emd_gpu(set1, set2) 

# Benchmarking
@benchmark emd_gpu(set1, set2)
@benchmark emd_cpu(set1, set2)
