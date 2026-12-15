| dependent_variable   | variable      |     coef |   std_err |   t_stat |   p_value |   ci_95_low |   ci_95_high |   n_obs |   r_squared | cov_type                   |
|:---------------------|:--------------|---------:|----------:|---------:|----------:|------------:|-------------:|--------:|------------:|:---------------------------|
| gold_ret_pct         | const         | 0.584642 |  0.320044 |   1.8268 |    0.0677 |   -0.042633 |     1.21192  |     196 |      0.0167 | Newey-West HAC (maxlags=3) |
| gold_ret_pct         | oil_ret_pct   | 0.015106 |  0.044771 |   0.3374 |    0.7358 |   -0.072645 |     0.102856 |     196 |      0.0167 | Newey-West HAC (maxlags=3) |
| gold_ret_pct         | R_oil_x_crash | 0.035861 |  0.057695 |   0.6216 |    0.5342 |   -0.07722  |     0.148942 |     196 |      0.0167 | Newey-West HAC (maxlags=3) |
| gold_ret_pct         | D_high_GPR    | 0.498081 |  0.928656 |   0.5363 |    0.5917 |   -1.32205  |     2.31821  |     196 |      0.0167 | Newey-West HAC (maxlags=3) |
| gold_ret_pct         | D_high_VIX    | 1.52773  |  1.15009  |   1.3284 |    0.1841 |   -0.726406 |     3.78187  |     196 |      0.0167 | Newey-West HAC (maxlags=3) |