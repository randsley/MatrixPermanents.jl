# # Statistics: order statistics of non-identical variables
#
# Let ``X_1,\dots,X_n`` be independent but **not** identically distributed, with
# distribution functions ``F_1,\dots,F_n``: lifetimes of components with different
# failure rates, completion times of heterogeneous tasks, p-values from tests of
# different power. The ``r``-th smallest value ``X_{(r)}`` (the time of the ``r``-th
# failure, the ``k``-out-of-``n`` system lifetime, the median) no longer has the simple
# binomial distribution of the i.i.d. case. Bapat and Beg (1989) expressed it through
# permanents:
#
# ```math
# P(X_{(r)} \le x) = \sum_{i=r}^{n} \frac{1}{i!\,(n-i)!}\,
# \operatorname{per}\bigl[\underbrace{F(x)\;\cdots\;F(x)}_{i}\;
# \underbrace{1-F(x)\;\cdots\;1-F(x)}_{n-i}\bigr],
# ```
#
# where ``F(x) = (F_1(x),\dots,F_n(x))^{\mathsf T}`` is repeated as ``i`` columns. Joint
# densities of several order statistics have the same form with more column blocks.
# These matrices are nonnegative with only a few distinct columns, which is exactly
# where the choice of algorithm matters for floating-point accuracy.

using MatrixPermanents, Random, Printf

function order_stat_cdf(F::AbstractVector, r)
    n = length(F)
    return sum(permanent(hcat(repeat(F, 1, i), repeat(one.(F) .- F, 1, n - i))) /
               (factorial(big(i)) * factorial(big(n - i))) for i in r:n)
end

# ## Exact checks
#
# With identical ``F_k = p`` the formula must reduce to the binomial tail
# ``\sum_{i\ge r}\binom{n}{i}p^i(1-p)^{n-i}``. With rational inputs the permanents are
# exact, so the identity can be checked exactly.

F = fill(2 // 5, 7)
order_stat_cdf(F, 3) == sum(binomial(7, i) * (2 // 5)^i * (3 // 5)^(7 - i) for i in 3:7)

# Non-identical uniforms ``X_k \sim U(0, b_k)`` at a rational point give an exact
# rational probability, here for the third smallest of six:

b = 1:6
order_stat_cdf([min(3 // 2 / bk, 1) for bk in b], 3)

# ## Heterogeneous exponential lifetimes
#
# Forty components with failure rates from 0.5 to 3. What is the probability that at
# least half have failed by time ``x = 0.6``? We compare the Bapat–Beg value with a
# Monte Carlo estimate.

n = 40
λ = range(0.5, 3.0; length = n)
x = 0.6
Fx = [1 - exp(-l * x) for l in λ]
p = Float64(order_stat_cdf(Fx, n ÷ 2))
rng = Xoshiro(3)
N = 200_000
hits = count(_ -> sort!([randexp(rng) / l for l in λ])[n ÷ 2] <= x, 1:N)
@printf("Bapat–Beg %.5f, Monte Carlo %.5f ± %.5f\n", p, hits / N, sqrt(p * (1 - p) / N))

# ## Floating point: why the algorithm matters
#
# For one order statistic there is also an ``O(n^2)`` recursion: the number of the
# events ``\{X_k \le x\}`` that occur has a Poisson-binomial distribution. It gives an
# independent reference, which we evaluate in 256-bit `BigFloat`:

function poisson_binomial(p)
    q = zeros(BigFloat, length(p) + 1)
    q[1] = 1
    for pk in big.(p), j in length(p):-1:0
        q[j + 1] = q[j + 1] * (1 - pk) + (j > 0 ? q[j] * pk : 0)
    end
    return q                                   # q[i+1] = P(exactly i events)
end

# Each Bapat–Beg term is ``\operatorname{per}(M_i)/(i!\,(n-i)!) = P(\text{exactly } i)``.
# To stay within `Float64` range we scale the entries by
# ``c = (i!\,(n-i)!)^{-1/n}``, so that ``\operatorname{per}(cM_i)`` is that probability.
# We compare two methods on the middle term, ``i = n/2``:
#
# * `:multiset`, Glynn's formula summed over the column multiplicities. It is fast, but
#   it is an alternating sum. Its terms are of the size of the products of row sums,
#   which here exceed the permanent by a factor that grows exponentially with ``n``.
# * `:multiset_dp`, a row-by-row expansion that counts the used columns of each class.
#   For a nonnegative matrix it adds only nonnegative numbers, so it cannot cancel.

logfact(k) = sum(log, 1:k; init = 0.0)
@printf("%5s  %13s  %13s\n", "n", ":multiset", ":multiset_dp")
for n in (20, 40, 60, 80, 100, 200, 400)
    Fn = [1 - exp(-l * 0.6) for l in range(0.5, 3.0; length = n)]
    i = n ÷ 2
    c = exp(-(logfact(i) + logfact(n - i)) / n)
    M = c .* hcat(repeat(Fn, 1, i), repeat(1 .- Fn, 1, n - i))
    truth = poisson_binomial(Fn)[i + 1]
    relerr(v) = Float64(abs(v - truth) / truth)
    @printf("%5d  %13.1e  %13.1e\n", n, relerr(permanent(M; method = :multiset)),
            relerr(permanent(M; method = :multiset_dp)))
end

# The alternating series has lost every significant digit by ``n = 100``. The DP
# stays near machine precision. With the default `method = :auto`, `permanent` selects
# `:multiset_dp` for nonnegative floating-point matrices with repeated columns, so the
# plain call gives the accurate value:

M = rand(Xoshiro(1), 100, 2)[:, repeat(1:2, 50)]
permanent(M) === permanent(M; method = :multiset_dp)

# ## Joint density of two order statistics
#
# For ``r < s`` and ``x < y`` the joint density of ``(X_{(r)}, X_{(s)})`` is (Bapat &
# Beg 1989)
#
# ```math
# f_{r,s}(x,y) = \frac{\operatorname{per}\bigl[F(x)^{(r-1)}\; f(x)\;
# (F(y)-F(x))^{(s-r-1)}\; f(y)\; (1-F(y))^{(n-s)}\bigr]}{(r-1)!\,(s-r-1)!\,(n-s)!},
# ```
#
# with ``v^{(k)}`` denoting ``k`` copies of the column ``v``, and ``f(x)`` the vector of
# densities. Five column classes, at most a few hundred states for the DP.

function joint_density(F, f, x, y, r, s)
    n = length(F)
    Fx, Fy = [g(x) for g in F], [g(y) for g in F]
    fx, fy = [g(x) for g in f], [g(y) for g in f]
    M = hcat(repeat(Fx, 1, r - 1), fx, repeat(Fy .- Fx, 1, s - r - 1), fy, repeat(1 .- Fy, 1, n - s))
    return permanent(M) / (factorial(r - 1) * factorial(s - r - 1) * factorial(n - s))
end

# Check against the i.i.d. uniform closed form, exactly in rationals:

n, r, s, x, y = 9, 3, 7, 1 // 4, 3 // 4
closed = factorial(n) // (factorial(r - 1) * factorial(s - r - 1) * factorial(n - s)) *
         x^(r - 1) * (y - x)^(s - r - 1) * (1 - y)^(n - s)
joint_density(fill(identity, n), fill(one, n), x, y, r, s) == closed

# And against Monte Carlo for twelve exponentials with different rates. We integrate
# the density over a box ``[x_0, x_1]\times[y_0, y_1]`` with the midpoint rule
# (64 density evaluations) and compare with the fraction of simulated samples in the box.

n, r, s = 12, 4, 9
λ = collect(range(0.5, 2.0; length = n))
Fs = [t -> 1 - exp(-l * t) for l in λ]
fs = [t -> l * exp(-l * t) for l in λ]
(x0, x1), (y0, y1), k = (0.3, 0.4), (0.85, 0.95), 8
hx, hy = (x1 - x0) / k, (y1 - y0) / k
P_box = sum(joint_density(Fs, fs, x0 + (a - 0.5) * hx, y0 + (b - 0.5) * hy, r, s)
            for a in 1:k, b in 1:k) * hx * hy
rng = Xoshiro(5)
N = 1_000_000
box = 0
for _ in 1:N
    v = sort!([randexp(rng) / l for l in λ])
    global box += (x0 < v[r] <= x1 && y0 < v[s] <= y1)
end
@printf("P(box): density %.5f, Monte Carlo %.5f ± %.5f\n", P_box, box / N, sqrt(box) / N)

# ## References
#
# * R. B. Bapat and M. I. Beg, *Order statistics for nonidentically distributed
#   variables and permanents*, Sankhyā Ser. A 51 (1989) 79–93,
#   [JSTOR 25050725](https://www.jstor.org/stable/25050725).
# * D. H. Glueck, A. Karimpour-Fard, J. Mandel, L. Hunter and K. E. Muller, *Fast
#   computation by block permanents of cumulative distribution functions of order
#   statistics from several populations*, Commun. Stat. Theory Methods 37 (2008)
#   2815–2824, [doi:10.1080/03610920802001896](https://doi.org/10.1080/03610920802001896).
