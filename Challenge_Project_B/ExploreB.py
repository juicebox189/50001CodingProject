from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PreprocessingB import CleaningPreprocessor

# Clarifies the path bc directories are #messy
BASE_DIR = Path(__file__).resolve().parent
FNAME = BASE_DIR / 'velodrome_alloys.xlsx'
OUT_DIR = BASE_DIR / 'explore_plots'
OUT_DIR.mkdir(exist_ok=True)

MISSING_MARKERS = [
    '', ' ', 'N/A', 'NA', 'n/a', 'na', 'null', 'None', '-', '?', '--', 'missing', 
    -999, -999.0, '-999', '-999.0', 999, 999.0, '999', '999.0'
]
STRUCTURE_MAP = {
    'fcc': 'FCC', 'bcc': 'BCC', 'hcp': 'HCP',
    'dia': 'DIA', 'tet': 'TET', 'cub': 'CUB',
}
SOLID_SOLUTION_MAP = {
    'yes': 1, 'y': 1, '1': 1, 'single phase': 1, 'true': 1,
    'no': 0, 'n': 0, '0': 0, 'two-phase': 0, 'false': 0,
}

# Exact column names from velodrome_alloys.xlsx ('samples' sheet)
NUMERIC_COLS = [
    'solute_at_pct', 'r_solvent_pm', 'chi_solvent', 'valence_solvent',
    'r_solute_pm', 'chi_solute', 'valence_solute', 'G_solvent_GPa',
    'Tm_solvent_K', 'density_solvent_g_cm3', 'anneal_T_C',
    'strength_increase_MPa', 'qc_strength_check_MPa', 'r_solute_A',
]
RAW_NUMERIC_FEATURES = [
    'solute_at_pct', 'r_solvent_pm', 'chi_solvent', 'valence_solvent',
    'r_solute_pm', 'chi_solute', 'valence_solute', 'G_solvent_GPa',
    'Tm_solvent_K', 'density_solvent_g_cm3',
]
STRUCTURE_COLS = ['structure_solvent', 'structure_solute']
CLS_ALL = RAW_NUMERIC_FEATURES + ['solid_solution']
REG_ALL = RAW_NUMERIC_FEATURES + ['strength_increase_MPa']
PAIR_DIFF_COLS = ['r_diff_pct', 'same_structure', 'chi_diff', 'valence_diff']
DROP_COLS = [
    'anneal_T_C', 'furnace_id', 'supplier', 'date_tested',
    'qc_strength_check_MPa', 'r_solute_A',
]

# Loading all three sheets and organizing the columns
elements = pd.read_excel(FNAME, sheet_name='elements')
cand_cols = pd.read_excel(FNAME, sheet_name='candidates', nrows=0).columns.tolist()
cand_numeric_cols = [c for c in NUMERIC_COLS if c in cand_cols]
cand_id_col = 'candidate_id' if 'candidate_id' in cand_cols else (
    'sample_id' if 'sample_id' in cand_cols else None
)

p_samples = CleaningPreprocessor(FNAME, sheet_name='samples')
p_samples.clean(
    target='solid_solution',
    markers=MISSING_MARKERS,
    numeric=NUMERIC_COLS,
    angstrom_col='r_solute_pm',
    elements_df=elements,
    categories_map={
        'solid_solution': SOLID_SOLUTION_MAP,
        'structure_solvent': STRUCTURE_MAP,
        'structure_solute': STRUCTURE_MAP,
    },
    ranges={'solute_at_pct': (0, 100)},
    id_column='sample_id',
    average_dups=True,
    impute_cols=['solute_at_pct'],
    impute_strategy='median',
)
samples = p_samples.data.copy()

p_candidates = CleaningPreprocessor(FNAME, sheet_name='candidates')
p_candidates.clean(
    markers=MISSING_MARKERS,
    numeric=cand_numeric_cols,
    angstrom_col='r_solute_pm',
    elements_df=elements,
    categories_map={
        'structure_solvent': STRUCTURE_MAP,
        'structure_solute': STRUCTURE_MAP,
    },
    ranges={'solute_at_pct': (0, 100)},
    id_column=cand_id_col,
)
candidates = p_candidates.data.copy()

# Dropping unimportant/redundant columns
to_drop = [c for c in DROP_COLS if c in samples.columns]
samples = samples.drop(columns=to_drop)
print(f'\nDropped {len(to_drop)} column(s) in ExploreB: {to_drop}')

# INFO ON ALL (including .describe())
print(f'samples: {samples.shape[0]} rows x {samples.shape[1]} columns')
samples.describe()
print(f'candidates: {candidates.shape[0]} rows x {candidates.shape[1]} columns')
candidates.describe()
print(f'elements: {elements.shape[0]} rows x {elements.shape[1]} columns')
elements.describe()

# Pairing sample and candidate atomic similarities
for frame in (samples, candidates):
    frame['r_diff_pct'] = (
        (frame['r_solute_pm'] - frame['r_solvent_pm']).abs() / frame['r_solvent_pm'] * 100.0
    )
    frame['same_structure'] = (frame['structure_solvent'] == frame['structure_solute']).astype(int)
    frame['chi_diff'] = (frame['chi_solute'] - frame['chi_solvent']).abs()
    frame['valence_diff'] = (frame['valence_solute'] - frame['valence_solvent']).abs()

# Analyzing samples
print('Samples info')
non_target_missing = samples.drop(columns=['strength_increase_MPa']).isna().sum().sum()
print(f'Missing cells (excl. strength_increase_MPa): {non_target_missing}')
print(samples[CLS_ALL].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

counts = samples['solid_solution'].value_counts().sort_index()
pcts = samples['solid_solution'].value_counts(normalize=True).sort_index() * 100
print('\nClass balance (solid_solution):')
for cls in counts.index:
    print(f'  {int(cls)}: {counts[cls]} ({pcts[cls]:.1f}%)')

for cat_col in ['solvent', 'structure_solvent', 'structure_solute', 'same_structure']:
    ct = pd.crosstab(samples[cat_col], samples['solid_solution'])
    ct['ss_rate_%'] = (samples.groupby(cat_col)['solid_solution'].mean() * 100).round(1)
    print(f'\nsolid_solution by {cat_col}:')
    print(ct)

# Histograms of all sample features and solid solutions (CLS_ALL)
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.ravel(), CLS_ALL):
    ax.hist(samples[col].dropna(), bins=20, edgecolor='black', alpha=0.8)
    ax.set_title(col)
    ax.set_ylabel('Count')
for ax in axes.ravel()[len(CLS_ALL):]:
    ax.set_visible(False)
fig.suptitle('Samples: Raw Feature & solid_solution Distributions', fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / 'samples_distributions.png', dpi=150)
plt.close(fig)

# Barcharts for two/one-phase and success rate by solvent
# Number of two-phase vs one-phase
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].bar(
    ['0 (Two-phase)', '1 (Solid sol.)'],
    [counts.get(0.0, 0), counts.get(1.0, 0)],
    color=['#c0392b', '#27ae60'],
    edgecolor='black',
)
axes[0].set_title('solid_solution Class Balance')
axes[0].set_ylabel('Count')

# Indicates difference in radius percent and successes
for label, color in [(0.0, '#c0392b'), (1.0, '#27ae60')]:
    subset = samples.loc[samples['solid_solution'] == label, 'r_diff_pct'].dropna()
    axes[1].hist(
        subset, bins=20, alpha=0.6, color=color, edgecolor='black',
        label=f'solid_solution={int(label)}',
    )
axes[1].set_xlabel('r_diff_pct (%)')
axes[1].set_ylabel('Count')
axes[1].set_title('Relative Radius Difference by Class')
axes[1].legend()

# Success rate per solvent
rate = samples.groupby('solvent')['solid_solution'].mean().sort_values() * 100
axes[2].barh(rate.index, rate.values, color='#2980b9', edgecolor='black')
axes[2].set_xlabel('Solid-Solution Rate (%)')
axes[2].set_xlim(0, 100)
axes[2].set_title('solid_solution Rate by solvent')

fig.tight_layout()
fig.savefig(OUT_DIR / 'samples_class_balance.png', dpi=150)
plt.close(fig)

# Solid solution rate vs structure barchart (one for solvent and one for solute)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, col in zip(axes, STRUCTURE_COLS):
    rate_st = samples.groupby(col)['solid_solution'].mean().sort_values() * 100
    ax.bar(rate_st.index, rate_st.values, color='#2980b9', edgecolor='black')
    ax.set_ylabel('Solid-Solution Rate (%)')
    ax.set_ylim(0, 100)
    ax.set_title(f'solid_solution Rate by {col}')
fig.tight_layout()
fig.savefig(OUT_DIR / 'samples_structure_rates.png', dpi=150)
plt.close(fig)

# Correlations heatmap for samples
corr_cls = samples[CLS_ALL].corr()
print('\nCorrelation with Solid Solution (Raw)')
print(corr_cls['solid_solution'].drop('solid_solution').sort_values(key=abs, ascending=False).round(3))

print('\nCorrelation with solid solution (Pairs)')
print(
    samples[PAIR_DIFF_COLS + ['solid_solution']].corr()['solid_solution']
    .drop('solid_solution').sort_values(key=abs, ascending=False).round(3)
)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr_cls.values, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(CLS_ALL)))
ax.set_yticks(range(len(CLS_ALL)))
ax.set_xticklabels(CLS_ALL, rotation=45, ha='right')
ax.set_yticklabels(CLS_ALL)
for i in range(len(CLS_ALL)):
    for j in range(len(CLS_ALL)):
        ax.text(j, i, f'{corr_cls.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7.5)
fig.colorbar(im, ax=ax, label='Pearson r')
ax.set_title('samples: Pearson Correlation Matrix (Part 1, Raw Features)')
fig.tight_layout()
fig.savefig(OUT_DIR / 'samples_correlations.png', dpi=150)
plt.close(fig)

# Pair-comparison scatter plots (element and structure)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for label, color, name in [(0.0, '#c0392b', 'Two-phase (0)'), (1.0, '#27ae60', 'Solid solution (1)')]:
    sub = samples[samples['solid_solution'] == label]
    m_same = sub['same_structure'] == 1
    axes[0].scatter(
        sub.loc[m_same, 'r_diff_pct'], sub.loc[m_same, 'chi_diff'],
        c=color, marker='o', alpha=0.65, label=f'{name}, same_structure=1',
    )
    axes[0].scatter(
        sub.loc[~m_same, 'r_diff_pct'], sub.loc[~m_same, 'chi_diff'],
        c=color, marker='x', alpha=0.65, label=f'{name}, same_structure=0',
    )
axes[0].set_xlabel('r_diff_pct (%)')
axes[0].set_ylabel('chi_diff')
axes[0].set_title('Element Similarity: r_diff_pct vs chi_diff')
axes[0].legend(fontsize=8)

same_sub = samples[samples['same_structure'] == 1]
for label, color, name in [(0.0, '#c0392b', 'Two-phase (0)'), (1.0, '#27ae60', 'Solid solution (1)')]:
    sub = same_sub[same_sub['solid_solution'] == label]
    axes[1].scatter(
        sub['r_diff_pct'], sub['solute_at_pct'],
        c=color, alpha=0.7, label=f'{name} (n={len(sub)})',
    )
axes[1].set_xlabel('r_diff_pct (%)')
axes[1].set_ylabel('solute_at_pct (at. %)')
axes[1].set_title(f'same_structure == 1 (n={len(same_sub)}): r_diff_pct vs solute_at_pct')
axes[1].legend(fontsize=8.5)

fig.tight_layout()
fig.savefig(OUT_DIR / 'samples_similarity_scatters.png', dpi=150)
plt.close(fig)

# Solid solutions
two_phase_with_str = samples.loc[samples['solid_solution'] == 0, 'strength_increase_MPa'].notna().sum()
solid_solutions = samples[samples['solid_solution'] == 1].dropna(subset=['strength_increase_MPa']).copy()
print('\nSolid Solutions Info')
print(
    f'Filtered to solid_solution == 1: {len(solid_solutions)} rows '
    f'(excluded {two_phase_with_str} two-phase rows with non-null strength_increase_MPa)'
)
print(
    f'Negative strength_increase_MPa rows: {(solid_solutions['strength_increase_MPa'] < 0).sum()} | '
    f'Zero r_diff_pct rows: {(solid_solutions['r_diff_pct'] == 0).sum()}'
)
print(solid_solutions[REG_ALL].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

for cat_col in STRUCTURE_COLS:
    print(f'\nstrength_increase_MPa by {cat_col} (solid_solution == 1):')
    print(solid_solutions.groupby(cat_col)['strength_increase_MPa'].describe().round(2))

print('\nLargest strength_increase_MPa rows (high-leverage check):')
print(solid_solutions.nlargest(5, 'strength_increase_MPa')[
    ['sample_id', 'solvent', 'solute', 'solute_at_pct', 'r_diff_pct', 'G_solvent_GPa', 'strength_increase_MPa']
].round(3).to_string(index=False))

# Correlation heatmap
corr_reg = solid_solutions[REG_ALL].corr()
ss_excl_max = solid_solutions.drop(index=solid_solutions['strength_increase_MPa'].idxmax())
corr_reg_excl_max = ss_excl_max[REG_ALL].corr()
print('\n Correlation with Stress Increase')
corr_comp = pd.DataFrame({
    f'all (n={len(solid_solutions)})': corr_reg['strength_increase_MPa'].drop('strength_increase_MPa'),
    f'excl_max (n={len(ss_excl_max)})': corr_reg_excl_max['strength_increase_MPa'].drop('strength_increase_MPa'),
}).sort_values(by=f'all (n={len(solid_solutions)})', key=abs, ascending=False).round(3)
print(corr_comp)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr_reg_excl_max.values, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(REG_ALL)))
ax.set_yticks(range(len(REG_ALL)))
ax.set_xticklabels(REG_ALL, rotation=45, ha='right')
ax.set_yticklabels(REG_ALL)
for i in range(len(REG_ALL)):
    for j in range(len(REG_ALL)):
        ax.text(j, i, f'{corr_reg_excl_max.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7.5)
fig.colorbar(im, ax=ax, label='Pearson r')
ax.set_title(f'solid_solution == 1 (excl. max row, n={len(ss_excl_max)}): Raw Feature Correlations')
fig.tight_layout()
fig.savefig(OUT_DIR / 'ss_correlations.png', dpi=150)
plt.close(fig)

# Scatter plot for solid solution vs everything (can get rid of)
fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
for ax, col in zip(axes.ravel(), RAW_NUMERIC_FEATURES):
    ax.scatter(solid_solutions[col], solid_solutions['strength_increase_MPa'], alpha=0.65, s=22)
    ax.set_xlabel(col)
    ax.set_ylabel('strength_increase_MPa')
    ax.set_title(f'{col} (r={corr_reg.loc[col, 'strength_increase_MPa']:.2f})', fontsize=9.5)
fig.suptitle('solid_solution == 1: Raw Numeric Features vs strength_increase_MPa', fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / 'ss_scatters_vs_strength.png', dpi=150)
plt.close(fig)

# Log-transform (seems more promising than above)
ss_log = solid_solutions[
    (solid_solutions['strength_increase_MPa'] > 0) & (solid_solutions['r_diff_pct'] > 0)
].copy()
ss_log['log_strength'] = np.log(ss_log['strength_increase_MPa'])
ss_log['log_r_diff_pct'] = np.log(ss_log['r_diff_pct'])
ss_log['log_G_solvent_GPa'] = np.log(ss_log['G_solvent_GPa'])
ss_log['log_solute_at_pct'] = np.log(ss_log['solute_at_pct'])
log_cols = ['log_r_diff_pct', 'log_G_solvent_GPa', 'log_solute_at_pct']
print(f'\nLog(strength) transformation correlations (n={len(ss_log)})')
print(ss_log[log_cols + ['log_strength']].corr()['log_strength'].drop('log_strength').round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col in zip(axes, log_cols):
    r_val = ss_log[col].corr(ss_log['log_strength'])
    ax.scatter(ss_log[col], ss_log['log_strength'], alpha=0.7, s=22)
    ax.set_xlabel(col)
    ax.set_ylabel('log(strength_increase_MPa)')
    ax.set_title(f'{col} vs log(strength) (r={r_val:.2f})')
fig.tight_layout()
fig.savefig(OUT_DIR / 'ss_log_scatters.png', dpi=150)
plt.close(fig)


print('\nCandidates Summary')
print(f'Shape: {candidates.shape} | Missing cells: {candidates.isna().sum().sum()}')
print('solvent counts and base-metal density (density_solvent_g_cm3):')
print(candidates.groupby('solvent')['density_solvent_g_cm3'].agg(['count', 'first']))

seen_pairs = set(zip(samples['solvent'], samples['solute']))
cand_seen = [((a, b) in seen_pairs) for a, b in zip(candidates['solvent'], candidates['solute'])]
print(f'\nCandidate (solvent, solute) pairs seen in samples: {sum(cand_seen)} / {len(candidates)}')

print(f'\nSaved {len(list(OUT_DIR.glob('*.png')))} plots to: {OUT_DIR}')