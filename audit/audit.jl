# Audit of Permanents.jl v0.2.0 (registered). Run with: julia --project=env_registered audit.jl
using Permanents, LinearAlgebra, Random, InteractiveUtils

section(s) = println("\n==== ", s, " ====")

function try_show(label, f)
    try
        r = f()
        println(rpad(label, 46), " => ", repr(r), "  ::", typeof(r))
    catch e
        println(rpad(label, 46), " => THROWS ", sprint(showerror, e; context=:limit => true) |> l -> first(split(l, '\n')))
    end
end

# Independent exact reference: naive sum over permutations (Heap's algorithm), generic T.
function ref_naive(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    n == 0 && return one(T)
    p = collect(1:n); c = ones(Int, n); s = zero(T) + prod(A[i, p[i]] for i in 1:n)
    i = 1
    while i <= n
        if c[i] < i
            j = isodd(i) ? 1 : c[i]
            p[j], p[i] = p[i], p[j]
            s += prod(A[k, p[k]] for k in 1:n)
            c[i] += 1; i = 1
        else
            c[i] = 1; i += 1
        end
    end
    return s
end

# High-precision reference: Glynn with Gray code in Complex{BigFloat}.
function ref_glynn_big(A::AbstractMatrix; prec=256)
    setprecision(BigFloat, prec) do
        B = Complex{BigFloat}.(A)
        n = size(B, 1)
        v = [sum(B[i, j] for i in 1:n) for j in 1:n]  # column sums, δ = all +1
        total = prod(v); sgn = 1; g = 0
        for k in 1:(2^(n - 1) - 1)
            gk = k ⊻ (k >> 1); bit = trailing_zeros(gk ⊻ g); i = bit + 1
            d = (gk >> bit) & 1 == 1 ? -2 : 2       # δ_i flips +1 → -1 (−2·row) or back
            for j in 1:n; v[j] += d * B[i, j]; end
            g = gk; sgn = -sgn
            total += sgn * prod(v)
        end
        total / BigFloat(2)^(n - 1)
    end
end

fourier(n) = [cispi(2 * j * k / n) for j in 0:n-1, k in 0:n-1]

section("1. Integer / BigInt / Rational inputs (ryser)")
Aeven = [1 1; 1 1]                      # row sums 2,2 (even)
Aodd  = [1 2; 3 4]                      # row sums 3,7 (odd), per = 10
try_show("ryser(Int, even row sums) [1 1;1 1]", () -> ryser(Aeven))
try_show("ryser(Int, odd row sums)  [1 2;3 4]", () -> ryser(Aodd))
try_show("ryser(BigInt, even)", () -> ryser(BigInt.(Aeven)))
try_show("ryser(BigInt, odd)", () -> ryser(BigInt.(Aodd)))
try_show("ryser(Rational, [1//2 1//3;1//5 1//7])", () -> ryser([1//2 1//3; 1//5 1//7]))
try_show("  exact answer", () -> 1//2*1//7 + 1//3*1//5)
try_show("ryser(Float64.(Aodd))", () -> ryser(Float64.(Aodd)))

section("2. Return types (fast_glynn_perm / naive)")
for (lbl, M) in (("Int", Aodd), ("BigInt", BigInt.(Aodd)), ("Rational", Rational{Int}.(Aodd)), ("ComplexF64", ComplexF64.(Aodd)))
    try_show("fast_glynn_perm($lbl)", () -> fast_glynn_perm(M))
    try_show("naive($lbl)", () -> naive(M))
end

section("3. Exactness at larger n (J_n, all-ones; per = n!)")
for n in (15, 20, 21, 22, 25)
    J = ones(Int, n, n); JB = ones(BigInt, n, n)
    exact = factorial(big(n))
    for (lbl, f) in (("ryser(Int J_$n)", () -> ryser(J)),
                     ("fast_glynn_perm(Int J_$n)", () -> fast_glynn_perm(J)),
                     ("fast_glynn_perm(BigInt J_$n)", () -> fast_glynn_perm(JB)))
        n >= 22 && occursin("BigInt", lbl) && continue
        try
            r = f()
            err = r isa Integer || r isa Rational ? big(r) - exact : BigFloat(r) - exact
            println(rpad(lbl, 34), " => ", r, " ::", typeof(r), "   (result − n!) = ", err)
        catch e
            println(rpad(lbl, 34), " => THROWS ", first(split(sprint(showerror, e), '\n')))
        end
    end
end

section("4. Random Int matrices vs exact naive (n = 1..8, entries -3:3)")
Random.seed!(1)
for n in 1:8
    A = rand(-3:3, n, n); ex = ref_naive(A)
    r1 = try ryser(A) catch e; typeof(e) end
    r2 = try fast_glynn_perm(A) catch e; typeof(e) end
    println("n=$n exact=$ex  ryser=$(repr(r1))  fast_glynn=$(repr(r2))")
end

section("5. Edge cases")
try_show("ryser(0×0 Float64)", () -> ryser(zeros(0, 0)))
try_show("fast_glynn_perm(0×0 Float64)", () -> fast_glynn_perm(zeros(0, 0)))
try_show("ryser(1×1 [5.0])", () -> ryser(fill(5.0, 1, 1)))
try_show("fast_glynn_perm(1×1 [5.0])", () -> fast_glynn_perm(fill(5.0, 1, 1)))
try_show("ryser(2×3 rectangular)", () -> ryser(ones(2, 3)))
try_show("fast_glynn_perm(2×3 rectangular)", () -> fast_glynn_perm(ones(2, 3)))

section("6. Fourier-matrix permanents (ComplexF64 input)")
claimed = Dict(13 => 175747, 17 => 25219857, 21 => 4548104883)
for n in (13, 17, 21)
    F = fourier(n)
    t_ref = @elapsed ref = ref_glynn_big(F)
    println("n=$n  BigFloat(256-bit) reference = ", round(real(ref); digits=6), " + ", Float64(imag(ref)), "im  ($(round(t_ref; digits=1)) s)   claimed = ", claimed[n])
    for (lbl, f) in (("ryser", ryser), ("fast_glynn_perm", fast_glynn_perm))
        r = f(F)
        println("    ", rpad(lbl, 16), " = ", r, "   |err| vs claimed = ", abs(r - claimed[n]), "   rel = ", abs(r - claimed[n]) / claimed[n])
    end
end

section("7. Type stability / allocations")
F16 = randn(16, 16)
ryser(F16); fast_glynn_perm(F16)
println("ryser(16×16 Float64):           allocated = ", @allocated(ryser(F16)), " bytes")
println("fast_glynn_perm(16×16 Float64): allocated = ", @allocated(fast_glynn_perm(F16)), " bytes  (2^15 = $(2^15) Gray steps)")
println("Inferred return type fast_glynn_perm(::Matrix{Float64}) = ", Base.return_types(fast_glynn_perm, (Matrix{Float64},)))
println("Inferred return type ryser(::Matrix{Float64})           = ", Base.return_types(ryser, (Matrix{Float64},)))
println("Inferred return type ryser(::Matrix{Int})               = ", Base.return_types(ryser, (Matrix{Int},)))
println("\n--- @code_warntype fast_glynn_perm(::Matrix{Float64}) (Locals / Body lines) ---")
io = IOBuffer(); code_warntype(io, fast_glynn_perm, (Matrix{Float64},))
for l in split(String(take!(io)), '\n')[1:22]; println(l); end
