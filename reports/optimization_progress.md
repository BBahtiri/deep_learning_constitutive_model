# Optimization progress

- Stage-1 reference (B1, fold F23): **16.366 MPa**
- valid stage-1 trials: 37; failed: 0
- best stage-1 score: **4.335 MPa**
- consecutive non-improving (<0.5%) trials at end: 15 (plateau rule: 25)

## Stage-2/3 results

| trial_id      | hypothesis                                        | family   |   score_MPa | fold_scores                                                                       |   seed | status   |
|:--------------|:--------------------------------------------------|:---------|------------:|:----------------------------------------------------------------------------------|-------:|:---------|
| ref_B1_stage2 | incumbent                                         | lstm_B1  |     9.44071 | {"F23": 16.366421960908774, "Fm20": 6.675251160150553, "F60": 5.280444041723015}  |     42 | ok       |
| t21_s2        | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.46978 | {"F23": 4.334928260603306, "Fm20": 2.6824101118810613, "F60": 3.3920065360825142} |     42 | ok       |
| t17_s2        | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.23669 | {"F23": 4.390769927018955, "Fm20": 2.2561378512133445, "F60": 3.0631593008228832} |     42 | ok       |
| t24_s2        | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.27151 | {"F23": 4.475014654286576, "Fm20": 2.212543656267034, "F60": 3.126963332578539}   |     42 | ok       |
| t27_s2        | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.40589 | {"F23": 4.566445765957134, "Fm20": 2.5766312523457575, "F60": 3.074595359223962}  |     42 | ok       |

| trial_id       | hypothesis                                        | family   |   score_MPa | fold_scores                                                                       |   seed | status   |
|:---------------|:--------------------------------------------------|:---------|------------:|:----------------------------------------------------------------------------------|-------:|:---------|
| t17_s3_seed7   | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     4.30999 | {"F23": 6.074854908763163, "Fm20": 3.401336290879588, "F60": 3.4537835431614825}  |      7 | ok       |
| t17_s3_seed123 | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     4.40722 | {"F23": 7.115890465946984, "Fm20": 2.2551920623867128, "F60": 3.850567845915295}  |    123 | ok       |
| t24_s3_seed7   | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.96922 | {"F23": 5.180267023293597, "Fm20": 3.2734070160686657, "F60": 3.453992710811047}  |      7 | ok       |
| t24_s3_seed123 | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |     3.7104  | {"F23": 5.238971506004006, "Fm20": 2.3546502558569977, "F60": 3.5375725930709727} |    123 | ok       |


## Stage-1 trial history

| trial_id      | hypothesis                                        | family   |   score_MPa |   runtime_min |
|:--------------|:--------------------------------------------------|:---------|------------:|--------------:|
| t0            | H2_invT+H3_unload+H1_zreg                         | gru      |      15.453 |         1.883 |
| t1            | H2_invT+H4_ramp+H1_zreg                           | gru      |       7.153 |         0.677 |
| t2            | H3_unload+H4_ramp+H6_z0                           | lstm     |       8.537 |         1.273 |
| t3            | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       7.015 |         4.317 |
| t4            | H5_expint+H2_invT+H3_unload+H6_z0                 | expint   |      14.9   |         1.718 |
| t5            | H2_invT+H4_ramp+H6_z0+H1_zreg                     | lstm     |      18.274 |         0.59  |
| t6            | H2_invT+H4_ramp+H1_zreg                           | lstm     |       7.44  |         1.416 |
| t7            | H4_ramp+H1_zreg                                   | lstm     |      16.087 |         0.7   |
| t8            | H2_invT+H3_unload+H4_ramp                         | lstm     |      21.504 |         0.632 |
| t9            | base_variation                                    | lstm     |       5.802 |         4.527 |
| t10           | H1_zreg                                           | gru      |      12.244 |         1.661 |
| t11           | H5_expint+H3_unload+H6_z0+H1_zreg                 | expint   |       5.777 |         3.607 |
| t12           | H5_expint+H3_unload+H6_z0+H1_zreg                 | expint   |       5.796 |         3.901 |
| t13           | H5_expint+H3_unload+H6_z0+H1_zreg                 | expint   |       5.736 |         4.644 |
| t14           | H5_expint+H3_unload+H6_z0+H1_zreg                 | expint   |       5.82  |         4.633 |
| t15           | H5_expint+H3_unload+H6_z0+H1_zreg                 | expint   |       5.899 |         4.724 |
| t16           | H5_expint+H2_invT+H3_unload+H6_z0+H1_zreg         | expint   |       5.315 |         3.853 |
| t17           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.391 |         4.284 |
| t18           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |      15.768 |         1.613 |
| t19           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       7.563 |         2.201 |
| t20           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.752 |         2.628 |
| t21           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.335 |         4.222 |
| t22           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.769 |         2.842 |
| t23           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.578 |         2.755 |
| t24           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.475 |         3.028 |
| t25           | H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg           | gru      |      11.032 |         1.208 |
| t26           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |      16.542 |         1.75  |
| t27           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.529 |         2.958 |
| t28           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       6.674 |         2.835 |
| t29           | H2_invT+H3_unload+H4_ramp+H6_z0                   | gru      |      13.827 |         1.417 |
| t30           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       7.108 |         3.018 |
| t31           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.618 |         3.026 |
| t32           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       4.734 |         3.961 |
| t33           | H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg           | gru      |      12.843 |         1.514 |
| t34           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       6.551 |         1.188 |
| t35           | H5_expint+H2_invT+H3_unload+H4_ramp+H6_z0+H1_zreg | expint   |       6.479 |         3.064 |
| ref_B1_stage1 | incumbent                                         | lstm_B1  |      16.366 |         2.314 |