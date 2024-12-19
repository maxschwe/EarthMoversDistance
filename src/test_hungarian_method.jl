using Random
using Hungarian

STARTING_POINT_INDEX = 1
POINT_COUNT = 1000

include("helpers.jl")


set1 = load_csv_file("Daten/Ball/Ball_6.csv", STARTING_POINT_INDEX, POINT_COUNT)

perm = randperm(POINT_COUNT)
println("Permutation: $perm\n")
set2 = set1[perm, :]

cost_matrix = [sum((set2[i, :] .- set1[j, :]) .^ 2) for i in 1:POINT_COUNT, j in 1:POINT_COUNT]

assignment, cost = hungarian(cost_matrix)

println("Cost: $cost\nMatching: $assignment")
