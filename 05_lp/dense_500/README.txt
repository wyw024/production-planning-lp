3 instances, 500 x 500, all a_ij nonzero (1..9).
Compare with sparse_500 (same size, 10% nonzero).
Format of every instance file: line 1 "m n"; line 2 c_1 ... c_n; then m lines, each "a_i1 ... a_in b_i" (space separated).
Problem: maximize c^T x subject to A x <= b, x >= 0.
