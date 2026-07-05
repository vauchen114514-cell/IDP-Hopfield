# Reproducibility Notes

## Protocol terminology

The manuscript uses:

- **M-mode** for stimulus-assisted retrieval.
- **A-mode** for autonomous retrieval.

## Final overlap averaging

Several experiments compute a trial-level final target overlap by averaging the
target overlap over the last 10% of the integration window. Reported mean final
target overlaps then average this trial-level value across repeated trials.

## Capacity criterion

For each stored-pattern number \(P\):

1. Run multiple trials.
2. Compute the final-window target overlap for each trial.
3. Count a trial as successful if that overlap is greater than 0.9.
4. Compute \(S(P)\), the fraction of successful trials.
5. Estimate \(P_c\) from the crossing \(S(P)=0.5\).
6. Report \(\alpha_c=P_c/N\).

The 50% crossing is an operational finite-size criterion. It is used to compare
topologies under the same protocol.

## Figure generation from included CSV files

The release includes selected CSV source data under `results/`. These files are
enough to regenerate the main analysis plots without rerunning all simulations.
Full simulation scripts are also included, but they may take longer to run.

## Localized corruption

"20% localized corruption" means that a contiguous block containing 20% of the
neurons is flipped to anti-pattern values before A-mode evolution. Similarly,
"40% localized corruption" refers to a stricter localized damage condition.

