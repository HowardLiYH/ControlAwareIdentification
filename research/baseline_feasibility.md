# Complete development baseline summary

EXPLORATORY; four independent base plants, correlated conditions averaged within plant

Costs are dimensionless expected finite-horizon quadratic costs; prediction error is squared Euclidean state error per transition. Means average all 24 conditions, equally weighting each of four base plants.

| Method | Mean true cost | Mean normalized regret | Max normalized regret | Prediction MSE | Mean fit CPU (s) | Nonconverged fits |
|---|---:|---:|---:|---:|---:|---:|
| B-Full | 7.919300923 | 0.000527316 | 0.001219626 | 0.042252428 | 0.000026 | 0 |
| B-LS | 7.942020079 | 0.003520803 | 0.018856179 | 0.050840760 | 0.002327 | 0 |
| B-Rollout | 7.953458244 | 0.005050887 | 0.030146968 | 0.052387951 | 0.008593 | 0 |
| B-TaskAwareRef | 7.954540976 | 0.005026518 | 0.022978273 | 0.055440880 | 0.002440 | 0 |
| B-DirectTeacher | 7.919313963 | 0.000528745 | 0.001224329 | 0.092241873 | 0.138354 | 24 |
| B-Oracle | 7.915059890 | 0.000000000 | 0.000000000 | 0.040468214 | 0.000000 | 0 |

See raw.csv for every unit/goal/condition, optimizer histories in condition JSON files, and summary.json for base-plant paired differences and descriptive intervals. The oracle is evaluator-only. Per-arm fit CPU for teacher-using arms excludes the separately recorded full-teacher fit; add teacher_fit_cpu_extra in raw.csv.
