from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PreprocessingA import CleaningPreprocessor

# Clarifies the path bc directories can sometimes be annoying
BASE_DIR = Path(__file__).resolve().parent
FNAME = BASE_DIR / 'velocita_tyre_compounds.xlsx'
OUT_DIR = BASE_DIR / 'explore_plots'
OUT_DIR.mkdir(exist_ok=True)

MARKERS = [
    '', ' ', 'N/A', 'NA', 'n/a', 'na', 'null', 'None', '-', '?', '--', 'missing',
    -999, -999.0, '-999', '-999.0', 999, 999.0, '999', '999.0'
]

W_COLS = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil']
BLEND_FEATURES = W_COLS + ['filler_phr', 'cure_time_min', 'mixer_temp_C']
BLEND_ALL = BLEND_FEATURES + ['Tg_measured_C']

p_blends = CleaningPreprocessor(FNAME, sheet_name='blends')
p_blends.clean(
    target='Tg_measured_C',
    markers=MARKERS,
    numeric=BLEND_ALL,
    kelvin_thresholds={'Tg_measured_C': 100},
    ranges={c: (0, 1) for c in W_COLS},
    id_column='blend_id',
    drop_cols=['dsc_onset_C', 'mixer_temp_F', 'operator', 'date_mixed'],
    average_dups=True,
    impute_strategy='median',
    mass_cols=W_COLS,
    mass_tol=0.01
)
df_blends = p_blends.data.copy()

p_tests = CleaningPreprocessor(FNAME, sheet_name='track_tests')
p_tests.clean(
    target='race_usable',
    markers=MARKERS,
    numeric=['T_tread_C', 'lap_delta_s'],
    kelvin_thresholds={'T_tread_C': 200},
    categories_map={
        'race_usable': {
            'yes': 1, 'y': 1, '1': 1, 'true': 1, 'usable': 1,
            'no': 0, 'n': 0, '0': 0, 'false': 0, 'not usable': 0,
        },
    },
    ranges={'T_tread_C': (20, 200)},
    id_column=None,
    drop_cols=['lap_delta_s'],
)
df_tests = p_tests.data.copy()

p_cand = CleaningPreprocessor(FNAME, sheet_name='candidates')
p_cand.clean(
    markers=MARKERS,
    numeric=BLEND_FEATURES + ['T_tread_C'],
    ranges={**{c: (0, 1) for c in W_COLS}, 'T_tread_C': (20, 200)},
    id_column='blend_id',
)
df_cand = p_cand.data.copy()

# BLENDS
print("\nBlends Info")
print(f"Shape: {df_blends.shape} | Missing cells: {df_blends.isna().sum().sum()}")
print(df_blends[BLEND_ALL].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

# Histograms
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, col in zip(axes.ravel(), BLEND_ALL):
     ax.hist(df_blends[col].dropna(), bins=20, edgecolor='black', alpha=0.8)
     ax.set_title(col)
     ax.set_ylabel('Count')
fig.suptitle('Blends: Feature & Target Distributions', fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / 'blends_distributions.png', dpi=150)
#plt.show()
plt.close(fig)

# Correlations Heatmap
corr = df_blends[BLEND_ALL].corr()
print("\nCorrelation with Glass Transition Temperature")
print(corr['Tg_measured_C'].drop('Tg_measured_C').sort_values(ascending=False).round(3))

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(BLEND_ALL)))
ax.set_yticks(range(len(BLEND_ALL)))
ax.set_xticklabels(BLEND_ALL, rotation=45, ha='right')
ax.set_yticklabels(BLEND_ALL)
for i in range(len(BLEND_ALL)):
    for j in range(len(BLEND_ALL)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', fontsize=8)
fig.colorbar(im, ax=ax, label='Pearson r')
ax.set_title('Blends: Correlation Matrix')
fig.tight_layout()
fig.savefig(OUT_DIR / 'blends_correlations.png', dpi=150)
#plt.show()
plt.close(fig)

# Scatter plots of every input feature vs Tg_measured_C
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, col in zip(axes.ravel(), BLEND_FEATURES):
    ax.scatter(df_blends[col], df_blends['Tg_measured_C'], alpha=0.6, s=20)
    ax.set_xlabel(col)
    ax.set_ylabel('Tg_measured_C (°C)')
    ax.set_title(f"{col} vs Tg (r = {corr.loc[col, 'Tg_measured_C']:.2f})")
fig.suptitle('Blends: Scatter Plots vs Tg_measured_C', fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / 'blends_scatters_vs_Tg.png', dpi=150)
#plt.show()
plt.close(fig)

# TRACK TESTS
print("\nTrack Tests Info")
print(f"Shape: {df_tests.shape} | Missing cells: {df_tests.isna().sum().sum()}")
print(f"Unique blend_ids: {df_tests['blend_id'].nunique()} / {len(df_tests)} rows (repeated blends across circuits)")
print(df_tests[['T_tread_C', 'race_usable']].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3))

counts = df_tests['race_usable'].value_counts().sort_index()
pcts = df_tests['race_usable'].value_counts(normalize=True).sort_index() * 100
print("\nClass balance (race_usable):")
for cls in counts.index:
    print(f"  {int(cls)}: {counts[cls]} ({pcts[cls]:.1f}%)")

# Normalizing circuit casing and whitespace
if 'circuit' in df_tests.columns:
    print("\nRaw circuit counts:")
    print(df_tests['circuit'].value_counts(dropna=False))
    df_tests['circuit_clean'] = df_tests['circuit'].astype(str).str.strip().str.title()
    ct = pd.crosstab(df_tests['circuit_clean'], df_tests['race_usable'])
    ct['usable_rate_%'] = (df_tests.groupby('circuit_clean')['race_usable'].mean() * 100).round(1)
    print("\nClass balance by circuit:")
    print(ct)

# Bar charts
# Number of race unusable vs number of race usable
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].bar(
    ['0 (Not usable)', '1 (Usable)'],
    [counts.get(0.0, 0), counts.get(1.0, 0)],
    color=['#c0392b', '#27ae60'],
    edgecolor='black',
)
axes[0].set_title('race_usable Class Balance')
axes[0].set_ylabel('Count')

# Usable/unusable distribution by class
for label, color in [(0.0, '#c0392b'), (1.0, '#27ae60')]:
    subset = df_tests.loc[df_tests['race_usable'] == label, 'T_tread_C'].dropna()
    axes[1].hist(subset, bins=18, alpha=0.6, color=color, edgecolor='black',
                 label=f'race_usable={int(label)}')
axes[1].set_xlabel('T_tread_C (°C)')
axes[1].set_ylabel('Count')
axes[1].set_title('T_tread_C Distribution by Class')
axes[1].legend()

# Usable rate per race circuit
if 'circuit_clean' in df_tests.columns:
    rate = df_tests.groupby('circuit_clean')['race_usable'].mean().sort_values() * 100
    axes[2].barh(rate.index, rate.values, color='#2980b9', edgecolor='black')
    axes[2].set_xlabel('Usable (%)')
    axes[2].set_xlim(0, 100)
    axes[2].set_title('Usable Rate by Circuit')

fig.tight_layout()
fig.savefig(OUT_DIR / 'track_tests_overview.png', dpi=150)
#plt.show()
plt.close(fig)

# Combining information (Scatter and bar chart highlighing usable vs unusable range for tread and Tg)
print("\nCombined information")
merged = df_tests.merge(df_blends, on='blend_id', how='inner')
merged['T_minus_Tg_C'] = merged['T_tread_C'] - merged['Tg_measured_C']
unmatched = df_tests['blend_id'].nunique() - merged['blend_id'].nunique()
print(f"\nMerged track_tests + blends: {merged.shape} (unmatched unique blend_ids: {unmatched})")

merged_cols = [c for c in BLEND_ALL + ['T_tread_C', 'T_minus_Tg_C', 'race_usable'] if c in merged.columns]
print("\nCorrelation for race usable")
print(merged[merged_cols].corr()['race_usable'].drop('race_usable').sort_values(ascending=False).round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for label, color, name in [(0.0, '#c0392b', 'Not usable (0)'), (1.0, '#27ae60', 'Usable (1)')]:
    sub = merged[merged['race_usable'] == label]
    axes[0].scatter(sub['Tg_measured_C'], sub['T_tread_C'], alpha=0.7, c=color, label=name)
    axes[1].hist(sub['T_minus_Tg_C'].dropna(), bins=18, alpha=0.6, color=color, edgecolor='black', label=name)

axes[0].set_xlabel('Tg_measured_C (°C)')
axes[0].set_ylabel('T_tread_C (°C)')
axes[0].set_title('T_tread_C vs Tg_measured_C by race_usable')
axes[0].legend()

axes[1].set_xlabel('T_tread_C - Tg_measured_C (°C)')
axes[1].set_ylabel('Count')
axes[1].set_title('Thermal Gap (T_tread - Tg) by race_usable')
axes[1].legend()

fig.tight_layout()
fig.savefig(OUT_DIR / 'merged_T_tread_vs_Tg.png', dpi=150)
#plt.show()
plt.close(fig)

print(f"\nSaved 5 plots to: {OUT_DIR}")