# Resolution sensitivity after the 0.6 holdout

The primary 20/40 solver missed the gate on the Re 140 random A input and all four rapidly driven inputs at Re 110 and 140. A pilot on those five raised the parent from 20 to 30 cells per diameter and the child from 40 to 60. All five wake errors fell below 0.7%. The 24 inputs of the original validation and both longer inputs are now **retrospective** for the new policy. Their original results remain separate.

## Freeze the second evaluation

Use 30/60 for nominal Re at least 100 or durations longer than 200 frames. Otherwise use the unmodified 20/40 solver. This empirical operating rule uses only the request known at initialization. Every case starts from the same 20-cell restart. Each model starts cold. Preserve the learned stencil, observation clock, grid policy in physical coordinates, flow integrator, duration and [original error limits](PROTOCOL_V6.md). No oracle decisions or retries using the solution error. This is a separate opt-in policy.

Run **nine fresh 200-frame tests** after committing the rule. Cross Re 70, 100 and 130 with random, rapid and burst signals in that order. Set each seed to 700000 + 10000 times the zero-based family index + ten times Re + 7. Each cell uses one input. Compare to the fixed 20/40 policy and to uniform grids with 20, 30 and 40 cells per diameter. Use a separate 60-cell reference. Publish every case including failures.

Time all three fresh rapid inputs with three balanced rounds each. Time the qualifying uniform baseline and the resolution policy, adding the original 20/40 path when it differs. Include all learning and initialization. Keep the same threshold, strict and from-rest comparisons. Report slowdowns. Rerun the policy retrospectively on all 26 prior test inputs for accuracy. Do not add those results to the nine.
