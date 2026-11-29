# In-place GMP kernel for the Gray-code series over BigInt.
#
# The generic kernel would allocate a fresh BigInt for every `+` and `*`, which is several
# allocations per matrix element per Gray step. Here all intermediate values live in
# preallocated BigInts that are updated with the mutating wrappers in `Base.GMP.MPZ`
# (mpz_add / mpz_sub / mpz_mul, which permit aliasing of output and input). After the
# first few steps the limb buffers stop growing, and the loop performs no allocation.

const MPZ = Base.GMP.MPZ

@inline function _mpz_product!(p::BigInt, v::Vector{BigInt})
    MPZ.set!(p, @inbounds v[1])
    @inbounds for i in 2:length(v)
        MPZ.mul!(p, p, v[i])
    end
    return p
end

@inline function _mpz_add_column!(v::Vector{BigInt}, D::Matrix{BigInt}, j::Int)
    @inbounds for i in eachindex(v)
        MPZ.add!(v[i], v[i], D[i, j])
    end
    return v
end

@inline function _mpz_sub_column!(v::Vector{BigInt}, D::Matrix{BigInt}, j::Int)
    @inbounds for i in eachindex(v)
        MPZ.sub!(v[i], v[i], D[i, j])
    end
    return v
end

@inline function _mpz_accumulate!(acc::BigInt, ::BigInt, ::AlternatingWeights, c::Int, p::BigInt)
    isodd(c) ? MPZ.sub!(acc, acc, p) : MPZ.add!(acc, acc, p)
    return acc
end

@inline function _mpz_accumulate!(acc::BigInt, tmp::BigInt, w::TableWeights{BigInt}, c::Int, p::BigInt)
    MPZ.mul!(tmp, @inbounds(w.table[c + 1]), p)
    MPZ.add!(acc, acc, tmp)
    return acc
end

function _gray_block_sum(D::Matrix{BigInt}, v0::Vector{BigInt}, w, lo::Int, hi::Int)
    v = BigInt[MPZ.set(x) for x in v0]
    g = lo ⊻ (lo >> 1)
    x = g
    while x != 0
        _mpz_add_column!(v, D, trailing_zeros(x) + 1)
        x &= x - 1
    end
    c = count_ones(g)
    acc = BigInt(0)
    p = BigInt(0)
    tmp = BigInt(0)
    if _needs_product(w, c)
        _mpz_accumulate!(acc, tmp, w, c, _mpz_product!(p, v))
    end
    for k in (lo + 1):(hi - 1)
        b = trailing_zeros(k)
        g ⊻= 1 << b
        if (g >> b) & 1 == 1
            c += 1
            _mpz_add_column!(v, D, b + 1)
        else
            c -= 1
            _mpz_sub_column!(v, D, b + 1)
        end
        if _needs_product(w, c)
            _mpz_accumulate!(acc, tmp, w, c, _mpz_product!(p, v))
        end
    end
    return acc
end
