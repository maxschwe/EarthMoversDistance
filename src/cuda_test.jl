using CUDA

function modify_matrix(A)
    A_gpu = CuArray(A)  # Move to GPU
    A_gpu .= A_gpu .+ 10  # Perform GPU computation
    return Array(A_gpu)  # Move back to CPU
end

M = rand(2, 2)
M_result = modify_matrix(M)

println(M_result)
