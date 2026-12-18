# Trustworthy Uncertainty in Bayesian Brain Tissue Segmentation: Variational vs. Monte Carlo Inference

Final project for ENM 5310 (Data-driven Modeling and Probabilistic Scientific Computing), University of Pennsylvania, Fall 2026.
Author: Andrés Garcia-Epelboim.

## Question

How faithfully does mean-field variational inference represent uncertainty in a derived measurement, gray-matter (GM) area, in Bayesian brain tissue segmentation, and how does this approximation error compare with error in the model itself?

We compute the same Gaussian–Potts posterior with mean-field and with Gibbs sampling on 2D slices of simulated T1 MRI (BrainWeb), validate both against exact enumeration, and compare their posterior uncertainty in GM area across noise levels and coupling strengths, with replicated noise realizations. We decompose the gap, test a linear-response correction, and measure model error against the phantom's ground truth.

## Main results

- Mean-field's per-pixel probabilities are nearly as accurate as Gibbs's, but it understates the posterior standard deviation of GM area by up to 59%, more at stronger coupling and higher noise. Across five independent noise realizations, the within-slice standard deviation of the ratio, averaged over slices, is 0.010–0.023.
- Averaged over slices, 69–94% of the missing variance comes from omitted correlations between pixels.
- Linear response (two extra mean-field runs) recovers most of it for β ≤ 1 (ratio 0.93–1.02), but becomes incomplete and unstable at strong coupling.
- The coupling estimated from the phantom's anatomy (maximum pseudo-likelihood, β̂ ≈ 1.69) is where mean-field is worst (understatement 22–56%), and slightly beyond it (β = 2.0, 9% noise) single-site Gibbs fails to mix adequately for GM area within our runs.
- Model error dominates: averaged over slices, both posteriors overestimate GM area by 11–61% (β ≤ 1.5), most likely because partial-volume pixels have no class in the model, and no nominal 95% interval contains the phantom's GM area.

## Model

For a masked 2D slice with 4-neighbor edges E, labels z_i ∈ {CSF, GM, WM} and intensities y_i:

$$p(\mathbf z \mid \mathbf y, \theta, \beta) \propto \prod_i \mathcal N(y_i \mid \mu_{z_i}, \sigma^2_{z_i}) \exp\Big(\beta \sum_{(i,j)\in E} \mathbb 1[z_i = z_j]\Big)$$

θ is fit once per image by a nonspatial Gaussian mixture (EM, five k-means++ restarts) and shared by all methods; β is varied over a grid.

## Repository layout

```
src/bayes_seg.py                               model, inference, diagnostics, metrics
tests/test_bayes_seg.py                        unit and correctness tests
notebooks/01_setup_and_validation.ipynb        data setup, EM fit, beta = 0 and exact-enumeration checks
notebooks/02_experiment_grid.ipynb             full grid: 3 slices x 6 noise levels x 9 betas (resumable)
notebooks/02b_analysis.ipynb                   SD ratios, variance decomposition, model error, diagnostics
notebooks/02c_rerun_flagged.ipynb              reruns flagged configurations with 4 x 5,000-sweep chains
notebooks/03_linear_response_beta_fuzzy.ipynb  linear response, anatomical beta, fuzzy vs. crisp areas
notebooks/04_replicates.ipynb                  5 independent noise realizations at 3% and 9% noise
notebooks/05_paper_figures.ipynb               figures for the report
scripts/consistency_update.py                  recomputes every number in the report from the CSVs
results/                                       created when the notebooks run (not included; regenerate with notebooks 02–04)
figures/                                       exploratory figures; figures/paper/ holds the report figures
report/                                        report PDF and LaTeX source
```

### What `src/bayes_seg.py` contains

- BrainWeb raw-volume loader (byte/short, gzip/bzip2, byte-order auto-detection), brain mask, 3-class labels (glial matter merged into WM)
- Nonspatial Gaussian mixture by EM with k-means++ restarts
- Mean-field VI with red–black (checkerboard) coordinate ascent, and the mean-field variance of GM area
- Red–black checkerboard Gibbs sampler; multi-chain version that advances all chains in one vectorized step
- Exact posterior by enumeration on small grids; most-ambiguous-patch selection
- Linear-response variance by central finite differences
- Maximum pseudo-likelihood estimate of β (golden-section search)
- Synthetic Rician noise for replicates
- Metrics: per-pixel total variation, Dice, binary log score, expected calibration error, rank-normalized split-R̂ and bulk ESS (ArviZ)

## Reproducing the results

1. Install dependencies: `pip install -r requirements.txt` (Google Colab already has all of them except possibly ArviZ).
2. Download the BrainWeb data (below) into `BrainWeb_data/`.
3. Run the tests: `python -m pytest -q tests` (13 tests).
4. Run the notebooks in order: 01, 02, 02b, 02c, 03, 04, 05. Notebooks 02 and 04 are the expensive ones (several hours on a Colab CPU); 02 saves after every configuration and can be resumed.

The notebooks were run on Google Colab with the project folder on Google Drive; set the project path in the first cell if running elsewhere. All randomness is seeded. Outputs are written to results/, which is not included in this repository.

## Data

Simulated MRI from [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) (normal brain). The data are **not** redistributed here. Download:

- Simulated T1, ICBM protocol, 1 mm slice thickness, 0% intensity non-uniformity (rf0), noise 0, 1, 3, 5, 7, 9% (raw short)
- Discrete anatomical model (raw byte) and fuzzy CSF, GM, WM, and glial-matter maps

Please cite:
- D. L. Collins et al., "Design and construction of a realistic digital brain phantom," *IEEE Transactions on Medical Imaging* 17(3):463–468, 1998.
- R. K.-S. Kwan, A. C. Evans, and G. B. Pike, "MRI simulation-based evaluation of image-processing and classification methods," *IEEE Transactions on Medical Imaging* 18(11):1085–1097, 1999.

## Limitations

2D slices from a single simulated subject; θ and β fixed rather than inferred (posteriors omit parameter uncertainty); brain mask taken from the phantom labels; Gaussian likelihood for Rician magnitude noise. See Section 5 of the report.
