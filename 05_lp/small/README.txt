7 dense instances with m = n = 4..10. a_ij in 1..9, b_i in 50..999, c_j in 1..20.
Small enough to debug by hand and to check the results.
Format of every instance file: line 1 "m n"; line 2 c_1 ... c_n; then m lines, each "a_i1 ... a_in b_i" (space separated).
Problem: maximize c^T x subject to A x <= b, x >= 0.
