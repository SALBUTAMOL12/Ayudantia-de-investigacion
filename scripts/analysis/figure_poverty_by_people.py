#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exhibit 2: poverty by ethnic group, 1992, 2002, 2017, 2024 (LASSO first stage, census persons).

Top panel: poverty rate of the non-indigenous, of all indigenous persons and of each people,
by census year (point estimates). Bottom panels: one per people, the difference in poverty
with the non-indigenous of the same census, with 90% and 95% intervals. Intervals are
percentiles of the difference across the 200 simulation replications (B_inter/simulations/
{year}_B_reps.npz), so they account for the correlation between the two rates (both use the
same coefficient and location-effect draws).

Ethnicity is the person's self-identification in each census: in 1992 asked of persons aged
14 and over with three peoples listed; in 2002 of everyone with eight; in 2017 and 2024 of
everyone (nine and ten peoples, plus ``other''). Poverty lines are each period's official lines,
so levels are not comparable across years (1992/2002 per-capita lines; 2017/2024 the 2024
methodology with the equivalence scale).

Outputs: results/figures/poverty_by_people.{pdf,png}, results/tables/poverty_by_people.csv,
macros in paper_numbers.tex.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.directories import data_inter, results_tables, results_figures
from scripts.tools.paper_results import write_macro

SIM = os.path.join(data_inter, 'simulations')
YEARS = [1992, 2002, 2017, 2024]
WORD = {1992: 'nineteen', 2002: 'twothousandtwo', 2017: 'seventeen', 2024: 'twentyfour'}
# census pueblo codes (harmonized in 02_census_harmonize) -> label; 2002 has no Diaguita (code 7)
PEOPLE = [(1, 'Mapuche'), (2, 'Aymara'), (3, 'Rapa Nui'), (4, 'Lickanantay'), (5, 'Quechua'), (6, 'Colla'),
          (7, 'Diaguita'), (8, 'Kawésqar'), (9, 'Yagán'), (10, 'Chango'), (11, 'Selk\'nam'), (12, 'Other')]
LISTED = {1992: {1, 2, 3}, 2002: {1, 2, 3, 4, 5, 6, 8, 9}, 2017: {1, 2, 3, 4, 5, 6, 7, 8, 9, 12},
          2024: {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}
COLORS = {1992: '#86b6ef', 2002: '#3987e5', 2017: '#1c5cab', 2024: '#0d366b'}   # ordinal blue ramp
MARKERS = {1992: 'o', 2002: 's', 2017: 'D', 2024: '^'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def load(year, spec='B'):
    z = np.load(os.path.join(SIM, f'{year}_{spec}_reps.npz'))
    rate = {}
    pp, pn = z['pueblo_poor'], z['pueblo_n']          # R x K
    for k in [0] + [k for k, _ in PEOPLE]:
        if k < len(pn) and pn[k] > 0 and (k == 0 or k in LISTED[year]):
            rate[k] = pp[:, k] / pn[k]
    e, en = z['eth_x_urban_poor'], z['eth_x_urban_n']  # codes ind*2+urban; ind 1 = indigenous
    rate['ind'] = (e[:, 2] + e[:, 3]) / (en[2] + en[3])
    rate['non'] = (e[:, 0] + e[:, 1]) / (en[0] + en[1])
    n = {k: (pn[k] if k not in ('ind', 'non') else (en[2] + en[3] if k == 'ind' else en[0] + en[1])) for k in rate}
    return rate, n


def main(spec='B'):
    rows = []
    for y in YEARS:
        rate, n = load(y, spec)
        base = rate[0]
        for k, r in rate.items():
            if k in (0, 'non'):
                continue
            d = r - base
            rows.append(dict(year=y, group=k, n=n[k], poor=r.mean(), poor_sd=r.std(ddof=1), diff=d.mean(),
                             lo95=np.percentile(d, 2.5), hi95=np.percentile(d, 97.5),
                             lo90=np.percentile(d, 5), hi90=np.percentile(d, 95)))
        rows.append(dict(year=y, group=0, n=n[0], poor=base.mean(), poor_sd=base.std(ddof=1), diff=0.0))
    df = pd.DataFrame(rows)
    lab = dict(PEOPLE); lab[0] = 'Non-indigenous'; lab['ind'] = 'All indigenous'
    df['label'] = df.group.map(lab)
    if spec != 'B':   # variant: table of estimates only, no figure or macros
        df.to_csv(os.path.join(data_inter, 'simulations', f'poverty_by_people_{spec}.csv'), index=False)
        print(df[['year', 'label', 'n', 'poor', 'diff', 'lo95', 'hi95']].to_string()); return df
    df.to_csv(os.path.join(results_tables, 'poverty_by_people.csv'), index=False)

    order = [0, 'ind'] + [k for k, _ in PEOPLE]
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'serif'})
    fig = plt.figure(figsize=(7.2, 9.6))
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.45], hspace=0.04)
    ax = top.subplots()
    off = {y: (i - 1.5) * 0.17 for i, y in enumerate(YEARS)}
    for y in YEARS:
        s = df[df.year == y].set_index('group')
        xs = [i + off[y] for i, k in enumerate(order) if k in s.index]
        ys = [100 * s.loc[k, 'poor'] for k in order if k in s.index]
        ax.scatter(xs, ys, s=22, color=COLORS[y], marker=MARKERS[y], label=str(y), zorder=3,
                   edgecolor='white', linewidth=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[k] for k in order], rotation=35, ha='right')
    ax.axvline(1.5, color=GRID, lw=1)
    ax.set_ylabel('Poverty rate (%)'); ax.set_ylim(0, None)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0.2)
    ax.set_title('A. Poverty rate by group and census', loc='left', fontsize=9.5, color=INK, pad=6)

    # bottom: differences with the non-indigenous, one panel per group
    panels = ['ind'] + [k for k, _ in PEOPLE if k != 12][:11]
    axs = bot.subplots(3, 4, sharey=True, gridspec_kw={'hspace': 0.55, 'wspace': 0.12})
    for j, k in enumerate(panels):
        a = axs[j // 4, j % 4]
        s = df[(df.group == k)].set_index('year')
        for i, y in enumerate(YEARS):
            if y not in s.index:
                continue
            r = s.loc[y]
            a.plot([i, i], [100 * r.lo95, 100 * r.hi95], color=COLORS[y], lw=1.0, solid_capstyle='butt')
            a.plot([i, i], [100 * r.lo90, 100 * r.hi90], color=COLORS[y], lw=3.0, solid_capstyle='butt')
            a.scatter([i], [100 * r['diff']], color=COLORS[y], marker=MARKERS[y], s=20, zorder=3,
                      edgecolor='white', linewidth=0.6)
        a.axhline(0, color=MUTED, lw=0.7)
        a.set_xlim(-0.6, 3.6); a.set_xticks(range(4)); a.set_xticklabels(["'92", "'02", "'17", "'24"])
        a.set_title(lab[k], fontsize=8.5, color=INK, loc='left')
        a.grid(axis='y', color=GRID, lw=0.6); a.set_axisbelow(True)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        if j % 4 == 0:
            a.set_ylabel('pp vs non-indig.')
    bot.suptitle('B. Difference with the non-indigenous (percentage points; thick bar 90%, thin bar 95% interval)',
                 x=0.02, ha='left', fontsize=9.5, color=INK)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(results_figures, f'poverty_by_people.{ext}'), bbox_inches='tight', dpi=200)

    for _, r in df.iterrows():
        if r.group in (0, 'ind', 1):
            g = {0: 'Non', 'ind': 'Ind', 1: 'Map'}[r.group]
            write_macro(f'pov{g}{WORD[r.year]}', 100 * r.poor)
            if r.group != 0:
                write_macro(f'gap{g}{WORD[r.year]}', 100 * r['diff'])
                write_macro(f'gap{g}Lo{WORD[r.year]}', 100 * r.lo95)
                write_macro(f'gap{g}Hi{WORD[r.year]}', 100 * r.hi95)
    print(df[['year', 'label', 'n', 'poor', 'diff', 'lo95', 'hi95']].to_string())


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else 'B')
