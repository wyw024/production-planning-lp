7 specially constructed instances, n = 4, 6, ..., 16 (m = n):
maximize sum_j 2^(n-j) x_j s.t. 2 * sum_{j<i} 2^(i-j) x_j + x_i <= 5^i, x >= 0.
With the usual entering rule (reduced cost of largest absolute value) the simplex method
needs 2^n - 1 pivots here. Compare it with choosing the entering variable at random.
Format of every instance file: line 1 "m n"; line 2 c_1 ... c_n; then m lines, each "a_i1 ... a_in b_i" (space separated).
Problem: maximize c^T x subject to A x <= b, x >= 0.
