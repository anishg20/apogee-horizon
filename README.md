# Apogee Horizon

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest%20%7C%20Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
[![Tests](https://github.com/anishg20/apogee-horizon/actions/workflows/tests.yml/badge.svg)](https://github.com/anishg20/apogee-horizon/actions/workflows/tests.yml)

Apogee Horizon connects a vertical rocket flight simulator to an interactive Streamlit dashboard. A Random Forest estimates peak altitude from the first second of synthetic telemetry, while an Isolation Forest flags unusual early-flight patterns. The project explores both what these models can learn and where a short observation window falls short.

This is an educational simulation. Results below measure performance on synthetic flights from the same simulator, not real rocket telemetry or flight-qualified software.

## Dashboard

![Actual local dashboard showing a simulated trajectory and apogee prediction](docs/dashboard.jpg)

- Adjust motor thrust from 20–50 N and burn duration from 0.5–2.0 seconds.
- Inject early burnout or increased drag and compare the predicted apogee with the simulated peak.
- Inspect altitude trajectories, feature importance, raw telemetry, and previous launches.
- Keep launch history within the current browser session; clearing history starts a fresh default launch.

The dashboard simulates a complete flight, then makes its prediction using only samples at or before one second. It does not stream data from hardware. “NOMINAL” means the anomaly detector did not flag the flight; it does not establish that no fault occurred.

## Architecture

```mermaid
flowchart TD
    Controls[Dashboard launch controls] --> Physics[physics.py: vertical flight dynamics]
    Generator[models.py: seeded training flight generation] --> Physics
    Physics --> Sensors[Noisy altitude and acceleration telemetry]
    Physics --> Truth[Noise-free sampled apogee: training target]
    Sensors --> Features[telemetry.py: first-second feature extraction]
    Features --> Training[Flight-level training dataset]
    Truth --> Training
    Training --> RF[Random Forest regressor]
    Training --> Nominal[Nominal flights only]
    Nominal --> IF[Isolation Forest]
    Features --> Inference[Prediction on current flight]
    RF --> Inference
    IF --> Inference
    Inference --> Dashboard[app.py: metrics, plots, telemetry and history]
    Sensors --> Dashboard
    Test[Separately generated held-out flights] --> Evaluation[evaluate.py: regression and detection metrics]
    RF --> Evaluation
    IF --> Evaluation
```

### Physics engine

The one-dimensional point-mass model integrates vertical motion with a 0.05 s semi-implicit Euler step:

- Acceleration: `a = (thrust - drag) / mass - g`.
- Signed drag: `drag = 0.5 * rho * Cd * area * v * abs(v)`; it opposes ascent and descent.
- Velocity updates before altitude: `v += a * dt`, then `h += v * dt`.
- Propellant mass decreases linearly during motor operation. Early burnout retains unused propellant.
- A ground reaction prevents downward movement on the launch pad; the simulation stops at landing and has a 120 s upper bound.

Defaults are 0.3 kg dry mass, 0.1 kg propellant, drag coefficient 0.75, reference area 0.005 m², air density 1.225 kg/m³, and gravity 9.81 m/s². Sensor noise has standard deviations of 0.5 m for altitude and 0.3 m/s² for acceleration. Measured altitude is clipped at ground level. `actual_apogee` is the maximum noise-free sampled altitude, not a noisy sensor maximum or exact continuous-time solution.

### Machine learning methodology

Training uses 500 complete flights generated with seed 42. Thrust and burn duration are independently sampled uniformly across the dashboard ranges. Each ten-flight block contains eight nominal flights, one early-burnout flight, and one high-drag flight. Burnout occurs at 30–60% of the commanded duration; the high-drag fault multiplies Cd by 2.5–4.0.

Six features summarize telemetry through one second: maximum acceleration, mean acceleration, acceleration standard deviation, last observed altitude, velocity estimated by trapezoidal acceleration integration, and that velocity squared. The acceleration is a simulated inertial acceleration; this is not a raw accelerometer processing pipeline.

The Random Forest averages 100 regression trees fitted to nominal and faulty training flights. The Isolation Forest learns only from the 400 nominal training flights. It isolates points using random feature splits; unusually short isolation paths produce higher anomaly scores. Its `contamination=0.05` setting sets a threshold from nominal training scores, rather than representing the test fault prevalence. Both estimators use `random_state=42` and are cached for dashboard use.

The feature-importance chart displays tree impurity importance, not causal explanations. Estimated velocity and its square are redundant; correlated features can divide importance between them.

## Measured evaluation

Run `python evaluate.py` to reproduce [the complete results](docs/evaluation.json). Evaluation uses 300 separately generated flights with seed 2026: 240 nominal, 30 early burnout, and 30 high drag. The test set is never passed to model fitting or threshold selection. These are single-split results; no confidence intervals or external validation are claimed.

| Regression metric | Held-out result |
| --- | ---: |
| Mean absolute error | 10.749 m |
| Root mean squared error | 16.508 m |
| R² | 0.9516 |
| Training-mean baseline MAE | 61.985 m |

| Anomaly detection metric | Held-out result |
| --- | ---: |
| Precision | 0.7143 |
| Recall | 0.3333 |
| F1 | 0.4545 |
| ROC AUC | 0.8387 |
| Average precision | 0.6372 |

Faults are the positive class. The confusion matrix contains **232 true negatives, 8 false positives, 40 false negatives, and 20 true positives**. The detector misses two-thirds of injected faults at its current threshold. Ranking metrics do not remove this operating-point limitation.

| Flight type | Test flights | Apogee MAE | Fraction flagged |
| --- | ---: | ---: | ---: |
| Nominal | 240 | 10.389 m | 3.33% |
| Early burnout | 30 | 11.829 m | 46.67% |
| High drag | 30 | 12.543 m | 20.00% |

### Leakage checks and limitations

- Each dataset row represents a separate complete flight. Training and test simulations use separate random seeds; telemetry samples from one flight are not split across datasets.
- Feature extraction explicitly selects only `time <= 1.0` and never reads `actual_apogee` or `true_alt`. A test changes future telemetry and ground-truth columns and verifies the features remain unchanged.
- Both datasets share the same physics assumptions and parameter distributions. This measures interpolation within the simulator, not transfer to real flights or unseen physical regimes.
- Thrust and commanded burn duration are not model inputs. Flights with similar first-second telemetry can have different remaining burn times and apogees. Early burnout can resemble a valid short burn, and some faults occur after the observation cutoff. This limits both prediction and fault identification.
- Mass, area, nominal drag coefficient, gravity, and atmospheric density are fixed in the generated data. There is no wind, attitude, staging, parachute, thrust curve, altitude-dependent atmosphere, sensor bias, dropout, or real motor/airframe validation.
- Discrete integration approximates burnout and peak altitude. An analytical constant-mass/no-drag test checks physical behavior and improving accuracy with a smaller step; it does not validate every flight regime.
- The detector threshold was fixed before evaluation. Improving it requires a separate validation set and a fresh untouched final test set. No test-set tuning was performed.
- Session history is in memory and is lost on reset or server restart. Repeated launches accumulate telemetry in that session.

Useful next experiments would include real telemetry validation, commanded motor parameters as model inputs, sensor fault scenarios, and validation-set threshold selection. These are future work, not implemented capabilities.

## Run locally

Use Python 3.14 (tested locally with 3.14.2) from the project root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dependencies are pinned in `requirements.txt`. No API keys, downloaded model weights, or external datasets are required. Models train from reproducible synthetic data at startup and are cached in the process.

```bash
python -m pip check
python -m unittest discover -s tests -v
python evaluate.py
```

The test suite covers core behavior, deterministic simulation, feature leakage boundaries, independent dataset generation, invalid parameters, launch-pad support, analytical ballistic motion and timestep convergence, fault effects, and Streamlit launch/history interactions. GitHub Actions runs dependency checks and the test suite on pushes and pull requests.

## Project structure

```text
apogee-horizon/
├── app.py                    # Streamlit entry point and session history
├── physics.py                # Flight integration and sensor simulation
├── telemetry.py              # First-second feature extraction
├── models.py                 # Seeded datasets and model training
├── evaluate.py               # Held-out evaluation and JSON report
├── visualization.py          # Trajectory and feature-importance plots
├── requirements.txt          # Pinned runtime dependencies
├── tests/
│   ├── test_core.py          # Original core smoke tests
│   └── test_validation.py    # Physics, leakage and UI regression tests
├── docs/
│   ├── dashboard.jpg         # Screenshot of the running dashboard
│   └── evaluation.json       # Reproducible measured results
└── .github/workflows/tests.yml
```

## Streamlit Community Cloud

Deploy the repository's `main` branch with `app.py` as the entry point and Python 3.14 in Advanced settings. Request `apogee-horizon` as the subdomain if available. The root `requirements.txt` supplies runtime dependencies. See [Streamlit's deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for the hosting workflow.
