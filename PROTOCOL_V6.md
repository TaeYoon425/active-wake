# Generalization under changing inlet conditions

## Split and decision rules

The seven 0.5 cases, including the failed Re 80 confirmation, are now development data. The new [inlets](wake/inlets.py) specify 24 held-out runs, two additional long runs and a timing subset before model selection. Generate uniform solutions independently. Keep the new trajectories and scores out of tuning. Commit the new predictor, grid rule and scoring code before scoring held-out candidates. Report all runs and keep any later changes separate.

- Cross three families, four nominal Reynolds numbers (60, 80, 110 and 140) and two independent seeds per cell. Each family has eight distinct inputs. The latter two Reynolds numbers are new to the online study.
- **Random** repeats the 0.5 stochastic law with new seeds. **Rapid** increases amplitude and shortens the knot intervals, with separate clocks for speed and skew. **Bursts** superposes unevenly spaced transient events and background drift. Both new families were excluded from development.
- Run 200 frames, score frames 81 through 200, and report the last 60 separately. Stress-test two additional traces for 400 frames, scoring frames 81 through 400 and the final 120. Do not pool these with the 24.
- Use a common coarse restart at 116 D/U and an independent 60-cell-per-diameter reference for each inlet. Compare velocity relative L2, mean drag relative error, lift RMSE and downstream transverse velocity RMSE with the 0.5 limits of 1%, 1%, 0.05 and 0.02 respectively. Use unshifted fields and original time stamps. No skipped steps or fine labels during integration. Report failure if any limit is exceeded.
- Compare to the coarsest passing uniform baseline among 20, 30 and 40 cells per diameter, in that order. Strict parity requires passing and all four errors at or below the comparator's. Keep the 30-cell results visible even if that grid fails. Include 0.5 and a forecast-disabled ablation. Evaluate both forecast models on the same observed history as well as the new model against the fine solution. Keep timing repetitions distinct from flow realizations.
- Benchmark the six specified cases in `TIMED` on a single CPU thread with at least three shuffled paired rounds, with all online fitting, grid decisions, remaps, solver and diagnostics inside the timer. Warm each method first. Separately include common spin-up. Exclude compilation, validation, scoring, reference generation and file I/O. Suppress ratios for failed comparisons. Only call a ratio above one a speedup. Replicate `random80a` on a Colab CPU with the uniform 30 comparator. Do not use concurrent accuracy runs for speed claims.
- Publish individual results and compare paired error changes by inlet. The endpoints are the number passing each gate and the distribution of errors across all 24 inputs. They cover a fixed two-dimensional confined channel. Seed counts and profile coverage limit inferences about other flows.

## Locked implementation

The submitted policy uses a 15-coefficient spatial and temporal model. It checks four variable-length lanes every five frames. A Reynolds-dependent nominal width comes from experiments on the seven development cases. The lane ends may move four parent cells either way around that width. A fixed rectangle uses the nominal width in each lane. The current-field ablation uses the same lane rule without a predictor. For the temporal regression comparison, replay the new trajectory from its initial field, fit the previous temporal model on that identical prefix and predict before revealing each next field.

Time the coarsest qualifying uniform grid, 0.5 and 0.6. Use a shuffled cyclic order to balance positions in three rounds. Repeat the shared spin-up in isolation for timing and verify that its initial field and each timed trajectory match their stored counterparts. Report the Colab rerun independently. The timing subset overlaps the generalization suite.

## Additional conditional timings

The original six timed conditions do not include any of the three strict passes found in the 24-case study. To measure the cost in those particular cases, time all three strict passes (random60a, rapid60b, bursts60b) with the identical locked harness, three methods, three rounds and single thread. This subset is selected **after** scoring and includes only Re 60. It supplies no further evidence about the frequency of strict parity.
