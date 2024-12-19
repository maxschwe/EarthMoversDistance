using CSV
using DataFrames

function load_csv_file(path, point_start_index, point_count)
    data_df = DataFrame(CSV.File(path))
    grp_time = groupby(data_df, :TimeStep)
    position = hcat(grp_time[1][!, :"Points:0"], grp_time[1][!, :"Points:1"], grp_time[1][!, :"Points:2"])[point_start_index:point_start_index+point_count-1, :]

    return position
end
