# Case study · Polyethylene pipe lifetime

[Du, Karve & Mahadevan (2024)](https://doi.org/10.1016/j.ijpvp.2023.105108) study the gap between accelerated validation tests and long-term use. The package offers the published consistency comparison and a separate weighted extension.

[Run the case study](../PE_pipe.ipynb) · [Application code](../jsd_consistency/cases/pe_pipe) · [Return to generic methods](methods.md)

![The weighted decision changes with priorities for Dataset I at 10 MPa.](priorities.svg)

The comparison above applies a post-publication extension to the rounded summary statistics. The model families, prior bounds and units live under `jsd_consistency.cases.pe_pipe`. The reusable selection functions have no dependency on these choices.

| Published shortlist | OC1 · 10 MPa | OC2 · 0.1 MPa |
| --- | --- | --- |
| Dataset I · Tables 3–4 | RPM (BI) | BG (BI) |
| Dataset II · Tables 6–7 | RPM (BI) | NB2 (BI) |

## Published workflow

1. Calibrate on accelerated tests. Reserve independent observations for validation.
2. Screen using validation performance and model complexity. In Dataset I the paper discards ISO and requires at least 90% of the highest reliability. Dataset II uses its own comparison of the validation criteria and retains RPM and NB2.
3. For each shortlisted model and scenario, fix a reference input and compare its predictive law with the law at each sampled operating input. A joint minimum of mean and standard deviation wins the published comparisons. If the two moments disagree, `consistency_front` reports the nondominated set.

The paper calls the selection part a **two-step procedure**. The [summary CSV](../jsd_consistency/cases/pe_pipe/published.csv) transcribes the validation entries and reported moments in Tables 3, 4, 6 and 7. Blank entries mean that no consistency summary was reported. `published_evidence` selects only complete entries. These data verify the comparison on the reported shortlist, with no reconstruction of missing measurements or posterior samples.

## Model inputs and calibration

Public model inputs are ordered as $[P,T]$ with hoop stress in MPa and temperature in K. The output is $\ln(t)$ for lifetime $t$ in hours. Each design starts with $A+B/T$.

| Family | Remaining terms |
| --- | --- |
| RPM | $C\ln(P)/T$ |
| NB1 | $CP^2/T$ |
| NB2 | $C\ln(P)$ |
| BG | $CP/T$ |
| ISO | $C\ln(P)+D\ln(P)/T$ |

Equation 5 prints C twice. The four-parameter description and Tables 1, 2 and 5 motivate the distinct D coefficient. The older example in this repository omitted the division by temperature in RPM. That omission is corrected.

- `fit_ls` solves the linear system by least squares and checks rank. `scale="paper"` uses the square root of the calibration SSE as stated in Section 2.2.1. `scale="residual"` divides that scale by $\sqrt{n-p}$. The two settings imply different predictive uncertainty.
- `fit_bayes` uses the Dataset I uniform parameter boxes from Table 2 unless custom bounds are supplied. Independent proposals from the prior cancel the prior and proposal factors in the Metropolis ratio. The inherited working likelihood uses Gaussian residuals with scale $0.2 |y_i|$ fixed from the observed log response. This is a modeling choice. For other applications, check the observation model before adopting it.
- The chain uses log likelihoods and keeps the current state on rejection. Counting only accepted proposals changes the distribution. The default 200,000 states and 70% burn-in follow the study setup. Repeated states remain in the posterior. BI predictions propagate coefficient uncertainty only, as in the research workflow.
- The sampler reports a post-burn-in move rate. A low rate can yield very few effective draws, particularly with the broad ISO prior. Burn-in and move rate alone cannot establish convergence. Inspect multiple independent seeds, traces, effective sample sizes and sensitivity to bounds before drawing conclusions.

The public end-to-end example uses `synthetic_data`. The optional `load_grab1` importer expects a header followed by three rows of 18 values, in order of temperature, stress and base-10 log hours. It converts the response with $\ln(10)$ and assigns every third column to validation. The other columns form the 12-case calibration set. Keep private data and notebook outputs out of commits.

## Accuracy and complexity

Equation 14 gives the probability of a prediction falling inside an open tolerance interval around an observation. We average these probabilities, using radius `atol + rtol * abs(observation)`. The defaults are 0 and 0.10. This also handles negative values. At zero a positive absolute tolerance is needed for a nonempty band. A 10% tolerance in log hours means something different from 10% in hours.

`Validation.criteria(p)` evaluates Equations 15–17 with natural logarithms and validation SSE based on predictive means. The name `aicc` makes the finite-sample correction explicit. The paper uses $n\ln(\mathrm{SSE})$ in both AIC and BIC. The implementation follows this scale, so absolute numbers can differ from software using a Gaussian likelihood normalized by $n$.

Mixture MDL uses $R^2=1-\mathrm{SSE}/\mathrm{SST}$. For $R^2>p/n$, the regression F statistic uses $p-1$ and $n-p$ degrees of freedom, with an intercept included in $p$. Otherwise it uses the squared norm of the model output as specified in the article. The three diagnostics require $p\ge2$, $n>p+1$ and positive SSE. Explicit conventions are important for the six-case validation split.

## Consistency and numerical conventions

Each operating sample induces one divergence $J_i$ between the reference and perturbed output distributions. For $M=(P+Q)/2$ the implementation uses

$$
J(P,Q)=\tfrac12 D_{\mathrm{KL}}(P\parallel M)+\tfrac12 D_{\mathrm{KL}}(Q\parallel M).
$$

Natural logs give $0\le J\le\ln 2$. SciPy's `jensenshannon` returns $\sqrt{J}$. For comparison with distance-based workflows, use `result.js_distances`. Taking the square root of a mean divergence generally differs from averaging the individual distances. The published summaries are interpreted according to their table labels. Their provenance cannot be inferred from rounded moments alone.

- `jsd_masses` normalizes each vector separately on an aligned support.
- `jsd_distributions` pools quantile edges from both distributions. Differences of each CDF give bin masses, including tail bins. This avoids a single uniform grid missing a narrow distribution. The finite partition can underestimate divergence. For PDF-only objects the fallback uses midpoint integration on merged grids with finite bounds.
- `jsd_samples` uses a shared histogram including the maximum value and supports unequal sample sizes. `jsd_samples_kde` offers a smoothing alternative for nonconstant draws. The histogram implementation corrects the original bin-endpoint arithmetic.
- Check stability under increasing `n_grid`, sample counts and several histogram resolutions. Fitted LS and BI models use different representations of predictive uncertainty. Very small score differences can depend on these choices.

OC1 and OC2 use a reference of 293 K and 10 or 0.1 MPa. For both scenarios temperature is uniform from 291 to 295 K. The lognormal stress has arithmetic mean $m$ and COV 0.2, implemented with log variance $v=\ln(1+0.2^2)$ and log mean $\ln(m)-v/2$. Candidates share operating draws.

## Weighted extension

The formula, default weights and cost scale are implementation choices for the later three-criterion proposal. They have not been validated by the 2024 paper.

**Accuracy** is a probability in $[0,1]$. **Simplicity** is $1/(1+c/c_0)$, where the nonnegative complexity cost $c$ may be a parameter count, effective dimension or measured resource cost. Pick one meaning and a common positive scale $c_0$ before comparing models. The API defaults to one cost unit. The pipe examples use three. Using full AIC, BIC or MDL as complexity would introduce fit a second time.

**Robustness** is $1-\sqrt{\mu_J^2+\sigma_J^2}/\ln 2$. Since $\mu_J^2+\sigma_J^2=E[J^2]$ for population moments, this penalizes both typical shifts and occasional large shifts. Its value is in $[0,1]$. This measures consistency under the specified perturbations. An unresponsive model can score highly.

`rank_models` normalizes three nonnegative weights to sum to one and adds their weighted utilities. A minimum validation floor is optional. With fixed evidence and cost scale, adding another candidate cannot change any existing score. Totals within $10^{-12}$ of first place are treated as tied. `weight_sweep` visits all nonnegative integer triples summing to `steps` and normalizes each triple. Grid frequencies describe sensitivity to preferences, without quantifying statistical uncertainty.

The figure on this page uses Dataset I under OC1, $c_0=3$ and the weight tuples `(5, 1, 1)`, `(1, 1, 1)` and `(1, 1, 5)`. Reported shortlists contain only three-parameter models. For those shortlists, increasing the complexity weight at fixed accuracy-to-robustness ratio compresses score gaps and eventually produces a tie at pure complexity. The simulated example includes four-parameter ISO models so that simplicity can distinguish candidates.
