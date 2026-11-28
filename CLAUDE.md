# Q-learning portfolio choice (FNCE 7370 term project)
Read DESIGN.md and instructions.md. DESIGN.md is the source of truth;
ask before changing any decision in it.

## Hard rules
- qlearning.py never receives mu, Sigma, or optimal weights.
- Never put the theoretical optimum in the action set.
- Theory and agent use identical constraints; everything stays daily.
- Never tune on the evaluation sample.
- All randomness uses a seeded numpy Generator passed in explicitly.

## Conventions
- Python 3.10+; numpy, pandas, scipy, matplotlib, yfinance, pytest.
  Ask before adding packages.
- All parameters in config.yaml. run_all.py reproduces every output.
- Outputs go to results/; never edit them by hand.
- Log each run in RESULTS_LOG.md (date, change, key numbers).

## Before saying done
Run pytest: portfolio counts, weights sum to 1, closed form matches solver,
no leakage into qlearning.py, same seed gives same results.

## Working style
Small steps. Flag surprising results and suggest a check.
