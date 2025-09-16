using Hungarian
using CUDA


""" 
Launch a CUDA kernel with automatically chosen block and thread configuration.

Arguments:
- `method`: the kernel function to be launched (Julia function).
- `max_total_threads`: maximum number of total threads to use.
- `args...`: additional arguments passed to the kernel.

Behavior:
Determines the recommended launch configuration (`CUDA.launch_configuration`) and selects 
`threads_per_block` and `blocks` so the GPU hardware is efficiently utilized. 
Note: Only as many blocks and threads are launched as are supported to run simultaneously on the hardware.
Therefore the kernels need to be written in a way, that they can possibly process multiple elements per thread.
The kernel is launched with these chosen values.

Returns:
- `(threads_per_block, blocks)` — the actual number of threads per block and blocks used.
"""
function launch(method, max_total_threads, args...)
    kernel = @cuda launch = false method(args...)
    max_blocks_and_threads = CUDA.launch_configuration(kernel.fun)
    # Suggested threads and blocks so hardware is fully utilized,
    # threads per block are multiples of 32 (warp size) and
    # shared memory per block should not be too high so memory latency is not too high
    max_threads_per_block = max_blocks_and_threads.threads
    max_hardware_blocks = max_blocks_and_threads.blocks

    threads_per_block = min(max_total_threads, max_threads_per_block)

    # Calculate how many blocks would be needed to cover all threads
    wanted_blocks = cld(max_total_threads, threads_per_block)

    blocks = min(wanted_blocks, max_hardware_blocks)
    kernel(args...; threads=threads_per_block, blocks=blocks)

    # println("Launched with: ", threads_per_block, " threads and ", blocks, " blocks")
    return threads_per_block, blocks
end

""" 
Launch a CUDA kernel with a fixed number of blocks.

Arguments:
- `method`: the kernel function to be launched.
- `wanted_threads_per_block`: desired number of threads per block (clamped to hardware max).
- `n_blocks`: fixed number of blocks to use.
- `args...`: additional arguments passed to the kernel.

Behavior:
Queries the maximum supported threads per block on the device, clamps the 
requested value, and launches the kernel with the given block count.

Returns:
- `(threads_per_block, n_blocks)` — the actual number of threads per block and blocks used.
"""
function launch_with_n_blocks(method, wanted_threads_per_block, n_blocks, args...)
    kernel = @cuda launch = false method(args...)
    max_threads_per_block = CUDA.launch_configuration(kernel.fun).threads

    threads_per_block = min(max_threads_per_block, wanted_threads_per_block)

    kernel(args...; threads=threads_per_block, blocks=n_blocks)

    # println("Launched with: ", threads_per_block, " threads and ", n_blocks, " fixed blocks")
    return threads_per_block, n_blocks
end

""" 
GPU kernel: Build the slack (cost) matrix based on Euclidean distances between two sets of points.

Arguments:
- `slack_d`: output n×n cost matrix (CuArray).
- `set1_d`, `set2_d`: input point sets (CuArray), one point per row.
- `n`: matrix dimension.

Behavior:
Each thread computes one or more elements of the cost matrix. For each 
(row, col) entry, it calculates the Euclidean distance between the 
corresponding points in `set1_d` and `set2_d` and stores it in `slack_d[row, col]`.
"""
function build_slack_matrix(slack_d, set1_d, set2_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    k = size(set1_d, 2)
    for i in start:stride:n*n
        row = cld(i, n)
        col = (i - 1) % n + 1

        cost = 0.0
        for j in 1:k
            cost += (set1_d[row, j] - set2_d[col, j])^2
        end

        slack_d[row, col] = sqrt(cost)
    end
end

""" 
GPU kernel: Compute the minimum value in each row of the slack matrix.

Arguments:
- `slack_d`: n×n cost matrix (CuArray).
- `mins_d`: output vector of row minima (CuArray).
- `n`: matrix dimension.
"""
function calc_min_rows!(slack_d, mins_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for row in start:stride:n
        min_val = slack_d[row, 1]
        for col = 2:n
            min_val = min(min_val, slack_d[row, col])
        end

        mins_d[row] = min_val
    end
end

""" 
GPU kernel: Compute the minimum value in each column of the slack matrix.

Arguments:
- `slack_d`: n×n cost matrix (CuArray).
- `mins_d`: output vector of column minima (CuArray).
- `n`: matrix dimension.
"""
function calc_min_cols!(slack_d, mins_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for col in start:stride:n
        min_val = slack_d[1, col]
        for row = 2:n
            min_val = min(min_val, slack_d[row, col])
        end

        mins_d[col] = min_val
    end
end

""" 
GPU kernel: Identify zeros in the slack matrix and store their positions.

Arguments:
- `slack_d`: n×n cost matrix (CuArray).
- `zeros_d`: output array storing coordinates of zeros.
- `n_zeros_per_block_d`: per-block zero counts (CuArray).
- `n_zeros`: total zero count (CuArray, scalar).
- `n`: matrix dimension.
- `entries_per_block`: number of entries assigned to each block.

Behavior:
For each zero entry found in the slack matrix, its (row, col) position is 
atomically stored into `zeros_d`. 
The zeros are grouped by blocks, so they can later be processed by more than the max_threads_per_block count.
"""
function compress_slack!(slack_d, zeros_d, n_zeros_per_block_d, n_zeros, n, entries_per_block)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n*n
        row = cld(i, n)
        col = (i - 1) % n + 1

        if slack_d[row, col] != 0.0
            continue
        end
        CUDA.@atomic n_zeros[1] += 1

        zeros_block_id = cld(i, entries_per_block)
        index_in_zeros_block = CUDA.atomic_add!(pointer(n_zeros_per_block_d, zeros_block_id), Int32(1)) + 1

        zeros_d[zeros_block_id, index_in_zeros_block, 1] = row
        zeros_d[zeros_block_id, index_in_zeros_block, 2] = col
    end
end

""" 
GPU kernel: Generate the initial assignment (starred zeros) for the Hungarian algorithm.

Arguments:
- `zeros_d`: array of zero positions.
- `n_zeros_per_block_d`: number of zeros per block.
- `row_covered_d`, `col_covered_d`: coverage masks for rows and columns.
- `col_of_star_at_row_d`, `row_of_star_at_col_d`: arrays storing the starred zero assignment.
- `repeat_kernel`: flag indicating whether the kernel should repeat.

Behavior:
Assigns initial "starred" zeros if their row and column are uncovered in a greedy fashion. 
Updates row/column cover masks accordingly. If a conflict arises (another thread
tries to star a zero in a covered row/column), it sets `repeat_kernel` to 1 to indicate that the kernel should be rerun.
"""
function initial_guess!(zeros_d, n_zeros_per_block_d, row_covered_d, col_covered_d, col_of_star_at_row_d, row_of_star_at_col_d, repeat_kernel)
    start = threadIdx().x
    stride = blockDim().x
    block_id = blockIdx().x

    repeat = CuStaticSharedArray(Int, 1)
    s_repeat_kernel = CuStaticSharedArray(Int, 1)

    if start == 1
        s_repeat_kernel[1] = 0
    end

    while true
        CUDA.sync_threads()
        if start == 1
            repeat[1] = 0
        end
        CUDA.sync_threads()

        for i in start:stride:n_zeros_per_block_d[block_id]
            row = zeros_d[block_id, i, 1]
            col = zeros_d[block_id, i, 2]

            if row_covered_d[row] != 0 || col_covered_d[col] != 0 || CUDA.atomic_xchg!(pointer(row_covered_d, row), Int32(1)) == 1
                continue
            end

            if CUDA.atomic_xchg!(pointer(col_covered_d, col), Int32(1)) == 1
                # another thread already took this column
                # therefore undo the row covering from before and also 
                # mark kernel to do a new loop because maybe a zero was already skipped, 
                # because this row was covered (not high probability but possible)
                row_covered_d[row] = 0
                repeat[1] = 1
                s_repeat_kernel[1] = 1
            else
                # star zero at this position
                col_of_star_at_row_d[row] = col
                row_of_star_at_col_d[col] = row
            end
        end

        CUDA.sync_threads()
        if repeat[1] == 0
            break
        end
    end

    if s_repeat_kernel[1] == 1
        repeat_kernel[1] = 1
    end

    return nothing
end

""" 
GPU kernel: Reset row and column covers, and reset the match count.

Arguments:
- `rows_covered`, `cols_covered`: row and column cover arrays.
- `n_matches`: number of current matches (scalar on device).
- `n`: problem size.

Behavior:
All rows and columns are marked uncovered, and the number of matches is reset to 0.
"""
function reset_covers!(rows_covered, cols_covered, n_matches, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n
        rows_covered[i] = 0
        cols_covered[i] = 0
    end
    if start == 1
        n_matches[1] = 0
    end
    return nothing
end

""" 
GPU kernel: Cover all columns that contain a starred zero.

Arguments:
- `col_of_star_at_row_d`: assignment array mapping rows to their starred columns.
- `col_covered_d`: output coverage mask for columns.
- `n_matches`: number of current matches (scalar on device).
- `n`: problem size.

Behavior:
Covers all columns that currently contain a starred zero. 
The number of matches is updated accordingly.
"""
function cover_starred_cols!(col_of_star_at_row_d, col_covered_d, n_matches, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for row in start:stride:n
        col = col_of_star_at_row_d[row]
        if col != 0
            col_covered_d[col] = 1
            CUDA.@atomic n_matches[1] += 1
        end
    end
    return nothing
end

""" 
GPU kernel: Reset prime and green markers used during augmentation.

Arguments:
- `col_of_prime_at_row_d`: primes assigned per row.
- `row_of_green_at_column_d`: greens assigned per column.
- `n`: problem size.

Behavior:
Resets all prime and green markers to 0.
"""
function reset_primes_and_greens!(col_of_prime_at_row_d, row_of_green_at_column_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n
        col_of_prime_at_row_d[i] = 0
        row_of_green_at_column_d[i] = 0
    end
    return nothing
end

""" 
GPU kernel: Switch column covers to row covers while processing uncovered zeros.

Arguments:
- `zeros_d`: zero positions.
- `n_zeros_per_block_d`: zeros per block.
- `row_covered_d`, `col_covered_d`: coverage masks.
- `col_of_star_at_row_d`, `col_of_prime_at_row_d`: assignment arrays.
- `repeat_kernel`: flag for repeat.
- `goto_5`: flag for transition to step 5 of Hungarian algorithm.

Behavior:
For uncovered zeros, assigns primes or prepares to build alternating paths. 
Controls algorithm flow (repeat vs. goto step 5).
"""
function switch_col_covers_to_row_covers!(zeros_d, n_zeros_per_block_d, row_covered_d, col_covered_d, col_of_star_at_row_d, col_of_prime_at_row_d, repeat_kernel, goto_5)
    s_found = CuStaticSharedArray(Int, 1)
    s_goto_5 = CuStaticSharedArray(Int, 1)
    s_repeat_kernel = CuStaticSharedArray(Int, 1)

    start = threadIdx().x
    stride = blockDim().x
    block_id = blockIdx().x

    if start == 1
        s_goto_5[1] = 0
        s_repeat_kernel[1] = 0
    end

    while true
        CUDA.sync_threads()
        if start == 1
            s_found[1] = 0
        end
        CUDA.sync_threads()

        for i in start:stride:n_zeros_per_block_d[block_id]
            row = zeros_d[block_id, i, 1]
            col = zeros_d[block_id, i, 2]

            col_of_star_at_cur_row = col_of_star_at_row_d[row]

            for j in 1:10
                if col_covered_d[col] == 1 || row_covered_d[row] == 1
                    continue
                end

                s_found[1] = 1
                s_repeat_kernel[1] = 1
                col_of_prime_at_row_d[row] = col

                if col_of_star_at_cur_row != 0
                    # star already in the same row as the uncovered zero 
                    # -> cover the row and uncover the column (more zeros now covered)
                    row_covered_d[row] = 1
                    CUDA.threadfence()
                    col_covered_d[col_of_star_at_cur_row] = 0
                else
                    s_goto_5[1] = 1
                end
            end
        end

        CUDA.sync_threads()
        if s_found[1] == 0 || s_goto_5[1] == 1
            break
        end
    end

    if start == 1
        if s_goto_5[1] == 1
            goto_5[1] = 1
        end
        if s_repeat_kernel[1] == 1
            repeat_kernel[1] = 1
        end
    end
    return nothing
end

""" 
GPU kernel: Build alternating paths of starred and primed zeros.

Arguments:
- `col_of_star_at_row_d`, `row_of_star_at_col_d`: starred zero assignment.
- `col_of_prime_at_row_d`: primed zeros.
- `row_of_green_at_column_d`: green path markers.
- `n`: problem size.

Behavior:
Constructs alternating paths between starred and primed zeros 
for use in augmenting the assignment.
"""
function eliminate_joining_paths!(col_of_star_at_row_d, row_of_star_at_col_d, col_of_prime_at_row_d, row_of_green_at_column_d, n)
    start = blockDim().x * (blockIdx().x - 1) + threadIdx().x
    stride = blockDim().x * gridDim().x

    for row in start:stride:n
        col_z0 = col_of_prime_at_row_d[row]
        if col_z0 == 0 || col_of_star_at_row_d[row] != 0
            continue
        end

        row_of_green_at_column_d[col_z0] = row

        row_z0 = row_of_star_at_col_d[col_z0]
        while row_z0 != 0
            col_z0 = col_of_prime_at_row_d[row_z0]
            row_of_green_at_column_d[col_z0] = row_z0

            row_z0 = row_of_star_at_col_d[col_z0]
        end
    end
end

""" 
GPU kernel: Apply alternating paths to update starred zero assignment.

Arguments:
- `col_of_star_at_row_d`, `row_of_star_at_col_d`: starred zero assignment arrays.
- `row_of_green_at_col_d`: green path markers.
- `n`: problem size.

Behavior:
Alternating paths are applied, flipping starred/primed zeros accordingly.
"""
function apply_alternating_paths!(col_of_star_at_row_d, row_of_star_at_col_d, row_of_green_at_col_d, n)
    start = blockDim().x * (blockIdx().x - 1) + threadIdx().x
    stride = blockDim().x * gridDim().x

    for col in start:stride:n
        row_z0 = row_of_green_at_col_d[col]
        if row_z0 == 0 || row_of_star_at_col_d[col] != 0
            continue
        end

        col_z2 = col_of_star_at_row_d[row_z0]
        col_of_star_at_row_d[row_z0] = col
        row_of_star_at_col_d[col] = row_z0

        while col_z2 != 0
            row_z0 = row_of_green_at_col_d[col_z2]
            col_z0 = col_z2
            col_z2 = col_of_star_at_row_d[row_z0]

            # star z2
            col_of_star_at_row_d[row_z0] = col_z0
            row_of_star_at_col_d[col_z0] = row_z0
        end
    end
end

""" 
GPU kernel: Initialize uncovered minima with `Inf`.

Arguments:
- `mins_d`: output vector initialized with infinities.
- `n`: problem size.
"""
function find_uncovered_min_init!(mins_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n
        mins_d[i] = Inf
    end
end

""" 
GPU kernel: Find uncovered minima in slack matrix.

Arguments:
- `slack_d`: slack (cost) matrix.
- `row_covered`, `col_covered`: coverage masks.
- `mins_d`: per-column minima.
- `n`: problem size.

Behavior:
Finds the smallest uncovered element in the slack matrix for each column.
"""
function find_uncovered_min_1!(slack_d, row_covered, col_covered, mins_d, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n*n
        row = cld(i, n)
        col = (i - 1) % n + 1

        if row_covered[row] == 1 || col_covered[col] == 1
            continue
        end

        value = slack_d[row, col]

        # helps to reduce atomic calls
        if value >= mins_d[col]
            continue
        end

        CUDA.@atomic mins_d[col] = min(mins_d[col], value)
    end
end

""" 
GPU kernel: Perform dual variable update in the Hungarian algorithm.

Arguments:
- `slack`: slack matrix.
- `covered_row`, `covered_col`: coverage masks.
- `uncovered_min`: scalar uncovered minimum.
- `n_zeros`, `n_zeros_per_block_d`: zero counters.
- `n_blocks`: number of blocks.
- `n`: problem size.

Behavior:
Adjusts the slack matrix by subtracting uncovered minima 
from completely uncovered zeros and adding uncovered minima to double covered zeros.
"""
function dual_update!(slack, covered_row, covered_col, uncovered_min, n_zeros, zeros_per_block_d, n_blocks, n)
    start = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = blockDim().x * gridDim().x

    for i in start:stride:n*n
        row = cld(i, n)
        col = (i - 1) % n + 1

        if covered_row[row] == 1 && covered_col[col] == 1
            slack[row, col] += uncovered_min[1]
        elseif covered_row[row] == 0 && covered_col[col] == 0
            slack[row, col] -= uncovered_min[1]
        end
    end

    if start == 1
        n_zeros[1] = 0
    end

    if start <= n_blocks
        zeros_per_block_d[start] = 0
    end

    return nothing
end

""" 
Compute the Earth Mover’s Distance (EMD) using a GPU-accelerated Hungarian algorithm.

Arguments:
- `set1`, `set2`: input point sets (n×d arrays).

Behavior:
Runs a GPU-based version of the Hungarian algorithm on the Euclidean distance 
cost matrix, iteratively updating slack, covers, and assignments until an 
optimal matching is found.

Returns:
- `assignment`: array of column indices assigned to each row.
- `cost`: total matching cost.
"""
function emd_gpu(set1, set2)
    n = size(set1, 1)
    m = size(set2, 1)

    if n != m
        error("This Hungarian algorithm requires a square cost matrix")
    end

    # compute block count for kernels that process zeros from the compressed zeros matrix
    # the zeros matrix is built based on these block counts
    # each column is then processed in a separate thread, 
    # so this number should be lower than the max threads per block
    MAX_COLUMNS_PER_BLOCK = 512 
    columns_per_block = min(n, MAX_COLUMNS_PER_BLOCK)
    entries_per_block = n * columns_per_block
    n_blocks = cld(n, columns_per_block)

    # debug
    iteration = 0

    # device memory
    set1_d = CuArray{Float32}(set1)
    set2_d = CuArray{Float32}(set2)
    slack_d = CuArray{Float32}(undef, n, n)
    mins_d = CuArray{Float32}(undef, n)

    zeros_d = CuArray{Int32}(undef, n, entries_per_block, 2)
    n_zeros_per_block_d = CUDA.zeros(Int32, n_blocks)

    col_of_star_at_row_d = CUDA.zeros(Int32, n)
    row_of_star_at_col_d = CUDA.zeros(Int32, n)
    row_covered_d = CUDA.zeros(Int32, n)
    col_covered_d = CUDA.zeros(Int32, n)
    col_of_prime_at_row_d = CUDA.zeros(Int32, n)
    row_of_green_at_column_d = CUDA.zeros(Int32, n)

    uncovered_min = CuArray([Inf])

    # unified memory: can be accessed both from CPU and GPU
    n_zeros = cu(zeros(Int, 1); unified=true)
    repeat_kernel = cu(zeros(Int, 1); unified=true)
    n_matches = cu(zeros(Int, 1); unified=true)
    goto_5 = cu(zeros(Int, 1); unified=true)

    # build cost matrix
    launch(build_slack_matrix, n * n, slack_d, set1_d, set2_d, n)
    CUDA.unsafe_free!(set1_d)
    CUDA.unsafe_free!(set2_d)

    # step 1a: subtract row and column minima
    # # println("Cost Matrix: ", slack_d)
    launch(calc_min_rows!, n, slack_d, mins_d, n)
    slack_d .-= mins_d

    launch(calc_min_cols!, n, slack_d, mins_d, n)
    slack_d .-= mins_d'

    # println("Reduced Cost Matrix: ", slack_d)

    # step 1b:compress slack matrix
    launch(compress_slack!, n * n, slack_d, zeros_d, n_zeros_per_block_d, n_zeros, n, entries_per_block)
    # println("Number of zeros: ", n_zeros[1])

    # prints zeros for debugging
    # @CUDA.allowscalar for i in 1:n_blocks
    #     println("Block $i has $(n_zeros_per_block_d[i]) zeros")
    #     for j in 1:n_zeros_per_block_d[i]
    #         println("  Zero $j: (", zeros_d[i, j, 1], ", ", zeros_d[i, j, 2], ")")
    #     end
    #     println()
    # end

    # step 2: find initial guess for matching
    threads = n_zeros[1]

    while true
        repeat_kernel[1] = 0
        launch_with_n_blocks(initial_guess!, threads, n_blocks, zeros_d, n_zeros_per_block_d, row_covered_d, col_covered_d, col_of_star_at_row_d, row_of_star_at_col_d, repeat_kernel)
        if repeat_kernel[1] == 0
            break
        end
    end
    # println("Initial assignment: ", col_of_star_at_row_d)
    # println("Row covered: ", row_covered_d)
    # println("Col covered: ", col_covered_d)

    while true
        # step 4: do resets and check if algorithm is finished
        launch(reset_covers!, n, row_covered_d, col_covered_d, n_matches, n)
        launch(cover_starred_cols!, n, col_of_star_at_row_d, col_covered_d, n_matches, n)

        # println("Iteration $iteration, $(n_matches[1]) matches")

        if n_matches[1] == n
            # a perfect matching was found
            break
        end
        launch(reset_primes_and_greens!, n, col_of_prime_at_row_d, row_of_green_at_column_d, n)

        while true
            # step 4: find better suiting row covers for col covers to cover more zeros
            while true
                goto_5[1] = 0
                repeat_kernel[1] = 0
                # println("Launching switch covers")
                launch_with_n_blocks(switch_col_covers_to_row_covers!, threads, n_blocks, zeros_d, n_zeros_per_block_d, row_covered_d, col_covered_d, col_of_star_at_row_d, col_of_prime_at_row_d, repeat_kernel, goto_5)

                if repeat_kernel[1] == 0 || goto_5[1] == 1
                    break
                end
            end

            # println("Current assignment: ", col_of_star_at_row_d)
            # println("Row covered: ", row_covered_d)
            # println("Col covered: ", col_covered_d)
            # println("Primes: ", col_of_prime_at_row_d)

            if goto_5[1] == 1
                break
            end

            # step 6: do the dual update step after finding the minimum uncovered value
            launch(find_uncovered_min_init!, n, mins_d, n)
            launch(find_uncovered_min_1!, n * n, slack_d, row_covered_d, col_covered_d, mins_d, n)
            @CUDA.allowscalar uncovered_min[1] = minimum(mins_d)
            # @CUDA.allowscalar println("Uncovered min: ", uncovered_min[1])
            launch(dual_update!, n * n, slack_d, row_covered_d, col_covered_d, uncovered_min, n_zeros, n_zeros_per_block_d, n_blocks, n)
            # println("Updated slack: ", slack_d)

            launch(compress_slack!, n * n, slack_d, zeros_d, n_zeros_per_block_d, n_zeros, n, entries_per_block)
        end

        # step 5: build alternating paths and update assignment to find the minimal vertex cover
        launch(eliminate_joining_paths!, n, col_of_star_at_row_d, row_of_star_at_col_d, col_of_prime_at_row_d, row_of_green_at_column_d, n)
        launch(apply_alternating_paths!, n, col_of_star_at_row_d, row_of_star_at_col_d, row_of_green_at_column_d, n)

        # println("Current assignment: ", col_of_star_at_row_d)
        # println("Row covered: ", row_covered_d)
        # println("Col covered: ", col_covered_d)
        # println("Primes: ", col_of_prime_at_row_d)

        iteration += 1
    end
    println("Iterations: ", iteration)
    assignment = Array(col_of_star_at_row_d)

    # calculate cost of the assignment
    cost = 0.0f0
    for row in 1:n
        col = assignment[row]

        cost += sqrt(sum((Float32.(set1[row, :]) .- Float32.(set2[col, :])) .^ 2))
    end

    return assignment, cost
end

""" 
Compute the Earth Mover’s Distance (EMD) using a CPU-based Hungarian algorithm.

Arguments:
- `set1`, `set2`: input point sets (n×d arrays).

Behavior:
Constructs the Euclidean distance cost matrix, then solves it using 
a CPU implementation of the Hungarian algorithm.

Returns:
- `assignment`: array of column indices assigned to each row.
- `cost`: total matching cost.
"""
function emd_cpu(set1, set2)
    cost_matrix = [sqrt(sum((Float32.(set1[i, :]) .- Float32.(set2[j, :])) .^ 2)) for i in 1:POINT_COUNT, j in 1:POINT_COUNT]

    assignment, cost = Hungarian.hungarian(cost_matrix)
    return assignment, cost
end
