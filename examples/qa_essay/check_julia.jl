# Read the 1D teaching design with BayesianMGMFRM.jl's scalar TAM bridge.
using BayesianMGMFRM, JSON3

d = JSON3.read(read(only(ARGS), String))
tensor(rows) = [Float64(rows[i][k][j]) for i in eachindex(rows),
                k in eachindex(first(rows)), j in eachindex(first(first(rows)))]
A, B = tensor(d.A), tensor(d.B)
Y = [isnothing(row[j]) ? NaN : Float64(row[j]) for row in d.resp, j in eachindex(first(d.resp))]
items = [string(row.Item, "/", row.Rater) for row in d.profiles]
m = BayesianMGMFRM.MRCML
spec = m.from_tam(A, Y; B=B, pid=String.(d.pid), item_names=items, parameter_names=String.(d.parameters))
back = m.to_tam(spec)

# The bridge can reorder profiles and store one row per observation. Compare
# person, score and category coefficients for every rating in either layout.
function observations(y, pid, a, b)
    sort([(string(pid[i]), y[i,j], Tuple(vec(a[j,:,:])), Tuple(vec(b[j,:,:])))
          for i in axes(y, 1) for j in axes(y, 2) if isfinite(y[i,j])])
end
@assert back.parameter_names == String.(d.parameters)
@assert all(iszero, back.offset)
@assert observations(Y, d.pid, A, B) == observations(back.resp, back.pid, back.A, back.B)
println("Julia 1D round trip: ", count(isfinite, Y), " ratings with matching person IDs, scores, A and B.")
