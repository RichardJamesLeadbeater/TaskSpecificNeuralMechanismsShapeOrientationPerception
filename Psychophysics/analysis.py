import os
import pandas as pd
import numpy as np
import itertools as itls
import scipy.stats as st
import statsmodels.formula.api as smf

from mytools.analysis import get_mean_data, get_ratio_data
from mytools.dframe_tools import (change_dframe_colnames, custom_sort, index_dframe, init_cols, to_csv_pkl)
from mytools.dict_tools import append_dicty
from statsmodels.stats.multitest import multipletests


def save_holm_results(pvals, experiment, analysis_label, stats_dir, alpha=.05):
    """Apply Holm correction and save raw and adjusted p-values."""
    labels = list(pvals)
    raw_pvals = np.asarray(list(pvals.values()), dtype=float)
    reject, adjusted, _, _ = multipletests(raw_pvals, alpha=alpha, method='holm')

    results = pd.DataFrame({
        'experiment': experiment,
        'analysis': analysis_label,
        'contrast': labels,
        'p_raw': raw_pvals,
        'p_holm': adjusted,
        'reject_holm': reject,
    })

    filename = f'{experiment}_{analysis_label}_lme_holm.csv'
    filename = filename.replace(' ', '_')

    results.to_csv(os.path.join(stats_dir, filename), index=False)
    return results


# Paths #
og_dir = os.getcwd()

# Analysis settings #
participants = [f"P{i + 1}" for i in range(8)]
sf = [2, 8, 16]

experiments = {
    'Contrast Detection': 'con_det',
    'Orientation Discrimination': 'ori_dis',
}

# Analyse each experiment #
for i_exp, task in experiments.items():

    ori_labels = ['horizontal', 'vertical', 'minus45', 'plus45', 'cardinal', 'oblique']

    # Paths for analysis of i_exp
    exp_dir = os.path.join(og_dir, i_exp)
    analysis_dir = os.path.join(exp_dir, 'analysis')
    summary_dir = os.path.join(analysis_dir, 'summary')
    ratio_dir = os.path.join(analysis_dir, 'ratios')
    stats_dir = os.path.join(analysis_dir, 'stats')

    for path in [summary_dir, ratio_dir, stats_dir]:
        os.makedirs(path, exist_ok=True)

    raw_dir = os.path.join(exp_dir, 'raw_data')

    # Raw data
    raw_data = pd.read_csv(os.path.join(raw_dir, "raw_anonymised.csv"))
    raw_data['spatial frequency'] = raw_data['spatial frequency'].astype(str)

    # SUMMARY DATA
    sum_cols = ['participant', 'orientation', 'spatial frequency', 'n_runs', 'threshold', 'sem', 'ci95']
    sum_data = init_cols(sum_cols)

    condition_cols = ['participant', 'orientation', 'spatial frequency']
    for i_p, i_ori, i_sf in itls.product(*(raw_data[col].unique() for col in condition_cols)):

        i_dframe = index_dframe(raw_data, ['participant', 'orientation', 'spatial frequency'],
                                [i_p, i_ori, i_sf], 'and')

        if i_dframe.empty:
            continue

        append_dicty(sum_data, [i_p, i_ori, i_sf, len(i_dframe), i_dframe['threshold'].mean(),
                                i_dframe['threshold'].sem(),
                                st.t.interval(0.95, len(i_dframe) - 1, loc=i_dframe['threshold'].mean(),
                                              scale=i_dframe['threshold'].sem())  # bounds of 95CI
                                ])

    # ===================================
    # SUMMARY DATA
    # ===================================
    sum_data = pd.DataFrame(sum_data).sort_values(by=sum_cols)
    sum_data = custom_sort(sum_data, ['participant', 'spatial frequency', 'orientation'],
                           ordered_labels=[participants, ['2', '8', '16'], ori_labels])

    # MEAN THRESHOLDS
    mean_data = get_mean_data(sum_data, cond_list=['orientation', 'spatial frequency'], dv='threshold')
    mean_data = custom_sort(mean_data, ['spatial frequency', 'orientation'],
                            ordered_labels=[['2', '8', '16'], ori_labels])

    # ===================================
    # RATIOS #
    # ===================================
    ratio_data, geomean_r_data = get_ratio_data(sum_data, cond_list=['participant', 'spatial frequency'],
                                                ori_label='orientation', ratio_list=['OEI', 'HVI'], dv='threshold')

    ratio_data = custom_sort(ratio_data, ['ratio', 'participant', 'spatial frequency', 'orientation'],
                             ordered_labels=[['OEI', 'HVI'], participants, ['2', '8', '16'], ori_labels])

    geomean_r_data = custom_sort(geomean_r_data, ['ratio', 'participant', 'spatial frequency', 'orientation'],
                                 ordered_labels=[['OEI', 'HVI'], participants, ['2', '8', '16'], ori_labels])

    # ===================================
    # Save outputs
    # ===================================
    to_csv_pkl(sum_data, summary_dir, f'summary_{task}', rnd=3, _pkl=False)
    to_csv_pkl(mean_data, summary_dir, f'mean_thresholds_{task}', rnd=3, _pkl=False)
    to_csv_pkl(ratio_data, ratio_dir, f'ratios_{task}', rnd=3, _pkl=False)
    to_csv_pkl(geomean_r_data, ratio_dir, f'geomean_ratios_{task}', rnd=3, _pkl=False)

    # =========================================================================================================
    # ===================================
    # LINEAR MIXED EFFECTS ANALYSIS
    # Fit a linear mixed-effects model with participant as a random intercept
    # ===================================
    # =========================================================================================================

    # Prepare data
    threshold_data = change_dframe_colnames(
        sum_data.copy(),
        ['spatial frequency'],
        ['SF'],
    )

    threshold_data['SF'] = pd.Categorical(
        threshold_data['SF'].astype(str),
        categories=['2', '8', '16'],
        ordered=True,
    )

    # ===================================
    # SAVE MODEL SUMMARY
    # ===================================

    def save_lme_summary(results, filename):
        """Save the model summary."""

        filepath = os.path.join(stats_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as file:
            file.write(results.summary().as_text())


    # ===================================
    # CARDINAL VERSUS OBLIQUE
    # 1. CvsO at each SF
    # 2. CvsO difference by SF
    # ===================================

    cardinal_oblique_data = index_dframe(
        threshold_data,
        ['orientation'],
        ['cardinal', 'oblique'],
        index_filter='or',
    )

    cardinal_oblique_pvals = {}
    cardinal_oblique_interaction_pvals = {}

    for ref_sf in ['2', '8', '16']:

        print(f'\n{task}: cardinal versus oblique at SF {ref_sf}')

        # Model terms
        orientation_term = (
            'C(orientation, Treatment(reference="cardinal"))'
        )
        sf_term = (
            f'C(SF, Treatment(reference="{ref_sf}"))'
        )

        model = smf.mixedlm(
            f'threshold ~ {orientation_term} * {sf_term}',
            data=cardinal_oblique_data,
            groups=cardinal_oblique_data['participant'],
        )

        results = model.fit()

        # Oblique minus cardinal at the reference SF
        cardinal_oblique_term = (
            'C(orientation, Treatment(reference="cardinal"))'
            '[T.oblique]'
        )

        cardinal_oblique_pvals[ref_sf] = (
            results.pvalues[cardinal_oblique_term]
        )

        save_lme_summary(
            results,
            f'{task}_refSF{ref_sf}_CvsO_thresholds_lme.txt',
        )

        # Compare CvsO effects using SF 16 as the reference
        if ref_sf == '16':
            cardinal_oblique_2_vs_16_term = (
                'C(orientation, Treatment(reference="cardinal"))[T.oblique]:'
                'C(SF, Treatment(reference="16"))[T.2]'
            )

            cardinal_oblique_8_vs_16_term = (
                'C(orientation, Treatment(reference="cardinal"))[T.oblique]:'
                'C(SF, Treatment(reference="16"))[T.8]'
            )

            cardinal_oblique_interaction_pvals = {
                '2_vs_16': results.pvalues[
                    cardinal_oblique_2_vs_16_term
                ],
                '8_vs_16': results.pvalues[
                    cardinal_oblique_8_vs_16_term
                ],
            }

    # Correct CvsO tests
    save_holm_results(
        cardinal_oblique_pvals,
        task,
        'CvsO_thresholds',
        stats_dir,
    )

    # Correct CvsO interaction tests
    save_holm_results(
        cardinal_oblique_interaction_pvals,
        task,
        'CvsO_thresholds_interactions',
        stats_dir,
    )

    # ===================================
    # MINUS 45 VERSUS PLUS 45
    # Difference at each SF
    # ===================================

    interoblique_data = index_dframe(
        threshold_data,
        ['orientation'],
        ['minus45', 'plus45'],
        index_filter='or',
    )

    interoblique_pvals = {}

    for ref_sf in ['2', '8', '16']:
        print(f'\n{task}: minus45 versus plus45 at SF {ref_sf}')

        # Model terms
        orientation_term = (
            'C(orientation, Treatment(reference="minus45"))'
        )
        sf_term = (
            f'C(SF, Treatment(reference="{ref_sf}"))'
        )

        model = smf.mixedlm(
            f'threshold ~ {orientation_term} * {sf_term}',
            data=interoblique_data,
            groups=interoblique_data['participant'],
        )

        results = model.fit()

        # Plus45 minus minus45 at the reference SF
        minus45_plus45_term = (
            'C(orientation, Treatment(reference="minus45"))'
            '[T.plus45]'
        )

        interoblique_pvals[ref_sf] = (
            results.pvalues[minus45_plus45_term]
        )

        save_lme_summary(
            results,
            f'{task}_refSF{ref_sf}_interoblique_lme.txt',
        )

    # Correct tests across SFs
    save_holm_results(
        interoblique_pvals,
        task,
        'interoblique',
        stats_dir,
    )

    # ===================================
    # HORIZONTAL VERSUS VERTICAL
    # Difference at each SF
    # ===================================

    intercardinal_data = index_dframe(
        threshold_data,
        ['orientation'],
        ['horizontal', 'vertical'],
        index_filter='or',
    )

    intercardinal_pvals = {}

    for ref_sf in ['2', '8', '16']:
        print(f'\n{task}: horizontal versus vertical at SF {ref_sf}')

        # Model terms
        orientation_term = (
            'C(orientation, Treatment(reference="horizontal"))'
        )
        sf_term = (
            f'C(SF, Treatment(reference="{ref_sf}"))'
        )

        model = smf.mixedlm(
            f'threshold ~ {orientation_term} * {sf_term}',
            data=intercardinal_data,
            groups=intercardinal_data['participant'],
        )

        results = model.fit()

        # Vertical minus horizontal at the reference SF
        horizontal_vertical_term = (
            'C(orientation, Treatment(reference="horizontal"))'
            '[T.vertical]'
        )

        intercardinal_pvals[ref_sf] = (
            results.pvalues[horizontal_vertical_term]
        )

        save_lme_summary(
            results,
            f'{task}_refSF{ref_sf}_intercardinal_lme.txt',
        )

    # Correct tests across SFs
    save_holm_results(
        intercardinal_pvals,
        task,
        'intercardinal',
        stats_dir,
    )

    # ===================================
    # SF EFFECTS BY ORIENTATION
    # All SF pairs for:
    # 1. Cardinal thresholds
    # 2. Oblique thresholds
    # ===================================

    for orientation in ['cardinal', 'oblique']:
        print(f'\n{task}: SF effects for {orientation} thresholds')

        orientation_data = index_dframe(
            threshold_data,
            ['orientation'],
            [orientation],
            index_filter='or',
        )

        orientation_sf_pvals = {}

        # -------------------------------
        # SF 2 AS REFERENCE
        # Tests 8 vs 2 and 16 vs 2
        # -------------------------------

        sf_term = 'C(SF, Treatment(reference="2"))'

        model = smf.mixedlm(
            f'threshold ~ {sf_term}',
            data=orientation_data,
            groups=orientation_data['participant'],
        )

        results = model.fit()

        sf_8_vs_2_term = (
            'C(SF, Treatment(reference="2"))[T.8]'
        )
        sf_16_vs_2_term = (
            'C(SF, Treatment(reference="2"))[T.16]'
        )

        orientation_sf_pvals.update({
            '8_vs_2': results.pvalues[sf_8_vs_2_term],
            '16_vs_2': results.pvalues[sf_16_vs_2_term],
        })

        save_lme_summary(
            results,
            f'{task}_refSF2_{orientation}_sf_lme.txt',
        )

        # -------------------------------
        # SF 8 AS REFERENCE
        # Tests 16 vs 8
        # -------------------------------

        sf_term = 'C(SF, Treatment(reference="8"))'

        model = smf.mixedlm(
            f'threshold ~ {sf_term}',
            data=orientation_data,
            groups=orientation_data['participant'],
        )

        results = model.fit()

        sf_16_vs_8_term = (
            'C(SF, Treatment(reference="8"))[T.16]'
        )

        orientation_sf_pvals['16_vs_8'] = (
            results.pvalues[sf_16_vs_8_term]
        )

        save_lme_summary(
            results,
            f'{task}_refSF8_{orientation}_sf_lme.txt',
        )

        # Correct the three SF tests
        save_holm_results(
            orientation_sf_pvals,
            task,
            f'{orientation}_sf',
            stats_dir,
        )

