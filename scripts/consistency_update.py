"""Recompute the paper's summary numbers with one consistent Gibbs reference.

Reads only the saved CSVs (no BrainWeb data needed) and prints every number
the report quotes, so the text can be checked against the files.

Gibbs reference used everywhere:
  * a configuration rerun in notebook 02c and resolved  -> long-run Gibbs SD and mean
  * rerun but not resolved                                -> excluded (NaN)
  * not flagged in the grid                               -> original grid values
The per-pixel marginals of the long runs were not saved, so the variance
decomposition keeps I_G (sum of p(1-p) from the original grid run) and only
replaces Var_G. The marginals are local quantities, and the log joint mixed
well in every flagged run, so this is the remaining approximation.

Usage (from the project root):
    python scripts/consistency_update.py --grid results/grid_v2 \
        --reps results/replicates_v1 --beta-hat 1.693
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['slice', 'noise', 'beta']
RHAT_MAX, ESS_MIN = 1.01, 400


def rng(s):
    return f'{s.min():.4f} to {s.max():.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='results/grid_v2')
    ap.add_argument('--reps', default='results/replicates_v1')
    ap.add_argument('--beta-hat', type=float, default=None,
                    help='anatomical beta (mean over slices); default: mean of 1.60, 1.72, 1.76')
    args = ap.parse_args()
    G, R = Path(args.grid), Path(args.reps)
    beta_hat = args.beta_hat if args.beta_hat is not None else np.mean([1.60, 1.72, 1.76])

    s = pd.read_csv(G / 'summary.csv')
    s['flag'] = (s.rhat_gm > RHAT_MAX) | (s.ess_gm < ESS_MIN)
    s['ref_sd'], s['ref_mean'] = s.g_sd, s.g_mean
    rr_path = G / 'rerun_flagged.csv'
    if rr_path.exists():
        rr = pd.read_csv(rr_path)
        s = s.merge(rr[KEY + ['g_sd', 'g_mean', 'resolved', 'rhat_gm', 'ess_gm']]
                    .rename(columns={'g_sd': 'rr_sd', 'g_mean': 'rr_mean', 'rhat_gm': 'rr_rhat',
                                     'ess_gm': 'rr_ess'}), on=KEY, how='left')
        has = s.rr_sd.notna()
        res = has & s.resolved.astype('boolean').fillna(False).astype(bool)
        s.loc[res, 'ref_sd'] = s.loc[res, 'rr_sd']
        s.loc[res, 'ref_mean'] = s.loc[res, 'rr_mean']
        s.loc[has & ~res, ['ref_sd', 'ref_mean']] = np.nan
        print(f'Reruns: {has.sum()} configurations, {res.sum()} resolved, {(has & ~res).sum()} unresolved')
        chg = (s.loc[res, 'rr_sd'] / s.loc[res, 'g_sd'] - 1).abs()
        print(f'  largest relative change in Gibbs SD among resolved: {100 * chg.max():.2f}%')
        print(s.loc[has, KEY + ['rhat_gm', 'ess_gm', 'rr_rhat', 'rr_ess', 'g_sd', 'rr_sd']].round(3).to_string(index=False))
    else:
        print('No rerun_flagged.csv found: flagged configurations kept as is.')
    unflagged_bad = s.flag & s.ref_sd.eq(s.g_sd)
    if unflagged_bad.any():
        print(f'WARNING: {unflagged_bad.sum()} flagged configurations have no rerun; excluded.')
        s.loc[unflagged_bad, ['ref_sd', 'ref_mean']] = np.nan
    s['ratio'] = s.mf_sd / s.ref_sd
    ok = s[s.ref_sd.notna()]

    print('\n=== Section 4.3: mean-field SD ratio ===')
    b0 = ok[ok.beta == 0]
    print('beta = 0 ratio range:', rng(b0.ratio))
    w = ok.loc[ok.ratio.idxmin()]
    print(f'largest understatement: {100 * (1 - w.ratio):.2f}% (slice {w.slice:.0f}, {w.noise:.0f}%, beta {w.beta}); '
          f'factor {1 / w.ratio:.2f}')
    tab = ok.groupby(['noise', 'beta']).ratio.agg(['mean', 'min', 'max'])
    print('Table 2 (mean, min, max over slices):')
    print(tab[tab.index.get_level_values('beta').isin([0.5, 1.0, 1.5])].round(2).to_string())
    spread = ok.groupby(['noise', 'beta']).ratio.agg(lambda x: x.max() - x.min())
    print('max spread across slices (beta <= 1.5):', round(spread[spread.index.get_level_values('beta') <= 1.5].max(), 3))
    print('MC error of Gibbs SD (heuristic SD/sqrt(2(ESS-1))), % of SD, beta <= 1.5:',
          rng(100 * (ok[ok.beta <= 1.5].g_sd_se / ok[ok.beta <= 1.5].g_sd)))
    if 'mf_dice_gm' in ok:
        print('max |Dice MF - Dice Gibbs| (grid runs):', round((ok.mf_dice_gm - ok.g_dice_gm).abs().max(), 4))
    for (n, b) in [(9, 1.5)]:
        t = s[(s.noise == n) & (s.beta == b)]
        print(f'TV at {n}%, beta {b}: mean {rng(t.tv_mean)}, max {rng(t.tv_max)}')

    print('\n=== Section 4.4: variance decomposition (Var_G from reference, I_G from grid run) ===')
    v = pd.read_csv(G / 'variance_decomposition.csv').merge(ok[KEY + ['ref_sd']], on=KEY, how='inner')
    v['var_ref'] = v.ref_sd ** 2
    v['cov_part2'] = v.var_ref - v.var_ind_g
    v['cov_share2'] = v.cov_part2 / (v.var_ref - v.var_mf)
    vp = v[v.beta > 0]
    print('negative marginal terms:', int((vp.marg_part < 0).sum()), '| negative covariance terms:', int((vp.cov_part2 < 0).sum()))
    print('individual cov share range:', rng(100 * vp.cov_share2))
    cs = vp.groupby(['noise', 'beta']).cov_share2.mean() * 100
    print('slice-averaged cov share range:', rng(cs))
    for b in [0.25, 1.5, 1.75, 2.0]:
        if b in cs.index.get_level_values('beta'):
            print(f'  beta {b}: {rng(cs.xs(b, level="beta"))}')

    print('\n=== Linear response (reference Gibbs SD) ===')
    lr = pd.read_csv(G / 'linear_response.csv').drop(columns=['g_sd', 'mf_ratio', 'lr_ratio'], errors='ignore')
    lr = lr.merge(s[KEY + ['ref_sd']], on=KEY)
    lr['mf_ratio'], lr['lr_ratio'] = lr.mf_sd / lr.ref_sd, lr.lr_sd / lr.ref_sd
    m = lr.dropna(subset=['ref_sd']).groupby(['noise', 'beta'])[['mf_ratio', 'lr_ratio']].mean()
    for lo, hi in [(0.0, 1.0), (1.5, 1.5), (2.0, 2.0)]:
        sub = m[(m.index.get_level_values('beta') >= lo) & (m.index.get_level_values('beta') <= hi)]
        print(f'beta {lo}-{hi}: LR {rng(sub.lr_ratio)} | MF {rng(sub.mf_ratio)}')
    print('max asymmetry, beta <= 1.5: %.4f' % lr[lr.beta <= 1.5].asym.max(),
          '| beta > 1.5: %.4f' % lr[lr.beta > 1.5].asym.max())
    print(f'\nInterpolated at beta_hat = {beta_hat:.3f} (linear in beta, slice means):')
    rows = []
    for n, g in m.groupby(level='noise'):
        g = g.droplevel('noise')
        rows.append(dict(noise=n, mf=np.interp(beta_hat, g.index, g.mf_ratio),
                         lr=np.interp(beta_hat, g.index, g.lr_ratio)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    if 1.75 in s.beta.values:
        r175 = ok[(ok.beta == 1.75) & (ok.noise == 9)]
        print('beta 1.75, 9%: per-slice MF ratio', r175.ratio.round(3).tolist())

    print('\n=== Section 4.5: model error ===')
    for lab, sub in [('beta <= 1.5', ok[ok.beta <= 1.5]), ('all reliable', ok)]:
        bias = 100 * (sub.ref_mean - sub.true_gm_area) / sub.true_gm_area
        zsc = (sub.ref_mean - sub.true_gm_area) / sub.ref_sd
        sb = bias.groupby([sub.noise, sub.beta]).mean()
        sz = zsc.groupby([sub.noise, sub.beta]).mean()
        print(f'{lab}: bias individual {rng(bias)}%, slice-averaged {rng(sb)}%; '
              f'SDs slice-averaged {rng(sz)}, individual {rng(zsc)}')
        print(f'   mean |MF mean - Gibbs mean| = {(sub.mf_mean - sub.ref_mean).abs().mean():.1f} mm^2; '
              f'mean |Gibbs bias| = {(sub.ref_mean - sub.true_gm_area).abs().mean():.0f} mm^2')
    e = s[s.beta <= 1.5]
    print('intervals containing truth (grid runs, beta <= 1.5): Gibbs',
          int(((e.g_lo <= e.true_gm_area) & (e.true_gm_area <= e.g_hi)).sum()),
          '| MF', int(((e.mf_lo <= e.true_gm_area) & (e.true_gm_area <= e.mf_hi)).sum()), 'of', len(e))
    fz_path = G / 'fuzzy_vs_crisp.csv'
    if fz_path.exists():
        fz = pd.read_csv(fz_path)
        f0 = fz[fz.noise == 0]
        print(f'fuzzy vs crisp at 0% noise, beta {f0.beta.unique()}: crisp bias {f0.bias_vs_crisp_pct.mean():.2f}%, '
              f'fuzzy bias {f0.bias_vs_fuzzy_pct.mean():.2f}%; '
              f'max |fuzzy-crisp|/crisp {100 * ((f0.fuzzy_in_mask - f0.crisp).abs() / f0.crisp).max():.2f}%')

    rp = R / 'replicates.csv'
    if rp.exists():
        print('\n=== Replicates ===')
        r = pd.read_csv(rp)
        r['flag'] = (r.rhat_gm > RHAT_MAX) | (r.ess_gm < ESS_MIN)
        for (n, b), g in r.groupby(['noise', 'beta']):
            w = g.groupby('slice').mf_ratio.std(ddof=1)
            p = g[~g.flag]
            gm = s[(s.noise == n) & (s.beta == b)].ratio.mean()
            print(f'{n}% beta {b}: MF {g.mf_ratio.mean():.3f}±{g.mf_ratio.std(ddof=1):.3f} '
                  f'LR {g.lr_ratio.mean():.3f}±{g.lr_ratio.std(ddof=1):.3f} | within-slice SD avg {w.mean():.4f} '
                  f'max {w.max():.4f} | flagged {int(g.flag.sum())}/{len(g)}; passing-only MF '
                  f'{p.mf_ratio.mean():.3f}±{p.mf_ratio.std(ddof=1):.3f} | grid {gm:.3f}, '
                  f'diff {abs(g.mf_ratio.mean() - gm):.4f}')


if __name__ == '__main__':
    main()
