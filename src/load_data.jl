#
# Copyright (c) 2023 Julian Trommer, Josef Kircher
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

using HDF5
using CSV
using DataFrames

i = 6
j = 10
x = 100
y = 400

# Pfald zu .csv Datei
source_i = pwd() * "/Daten/Ball/Ball_$i.csv"
source_j = pwd() * "/Daten/Ball/Ball_$j.csv"

# Einlesen der Datei als DataFrame
data_df_i = DataFrame(CSV.File(source_i))
data_df_j = DataFrame(CSV.File(source_j))

# Gruppieren nach Zeitschritten (aktuell CSV mit jeweils nur einem Zeitschritt)
grp_time_i = groupby(data_df, :TimeStep)
grp_time_j = groupby(data_df, :TimeStep)

# Auslesen der Position mit ID x -> y
position_i = hcat(grp_time_i[1][!,:"Points:0"], grp_time_i[1][!,:"Points:1"], grp_time_i[1][!,:"Points:2"])[x:y,:]
position_j = hcat(grp_time_j[1][!,:"Points:0"], grp_time_j[1][!,:"Points:1"], grp_time_j[1][!,:"Points:2"])[x:y,:]