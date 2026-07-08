# Heavy-Tailed Log Anomaly Benchmark

Parametric stochastic model, simulation benchmark, and detector suite for
unsupervised anomaly detection in heavy-tailed information-system logs.
Companion code for the paper:

> *A Parametric Stochastic Model and Mechanism-Complementary Hybrid Ensembles
> for Unsupervised Anomaly Detection in Heavy-Tailed Information System Logs*

## Components

| Module | Purpose |
|---|---|
| `loggen.py` | Stochastic log simulator: lognormal-Pareto activity mixture, non-homogeneous Poisson diurnal process, Zipf action law, student/staff population, six mechanism-typed anomaly operators at three severity levels |
| `features.py` | User-level behavioral features in four semantic views (volume / network / temporal / action) |
| `detectors.py` | Uniform detector pool (IF, LOF, OC-SVM, ECOD, autoencoder) and the mechanism-paired IF+AE rank-mean hybrid |
| `experiments.py` | Evaluation harness reproducing every table and figure of the paper |

## Install

```bash
pip install -r requirements.txt
```

## Reproduce the paper

```bash
python loggen.py               # sanity check: tail-regime presets
python experiments.py main     # main comparison (Table 3)
python experiments.py cont     # contamination sweep (Fig. 2)
python experiments.py tail     # tail-heaviness sweep (Fig. 4)
```

All experiments are deterministic given the seeds in the scripts.

## Generate a benchmark instance

```python
import loggen
log, labels = loggen.generate(n_users=5000, days=30, contamination=0.03,
                              sigma=0.52, pi=0.01, alpha=1.5, seed=42)
```

`log` is an event table `(user_id, timestamp, ip, action, success)`;
`labels` gives exact ground truth per user (`normal` or scenario/severity).

No operational or personal data is used in, or derivable from, this repository.

## License

MIT
