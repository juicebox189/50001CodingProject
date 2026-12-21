import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#reading all 3 excel sheets
sheets = pd.read_excel('Challenge_Project_A/velocita_tyre_compounds.xlsx', sheet_name=['blends', 'track_tests', 'candidates'])
blends, tests, candidates = sheets['blends'], sheets['track_tests'], sheets['candidates']

#checking dtype of columns
blends.info()

#for columns which should be floats but are currently objects, finding which entries cannot be converted to numbers
for col in ['w_SBR23', 'w_SBR40','w_BR','w_NR','w_resin','w_oil','filler_phr','cure_time_min','Tg_measured_C']:
    as_number = pd.to_numeric(blends[col], errors='coerce')
    bad = blends[col][as_number.isna() & blends[col].notna()]
    print(col, '->', sorted(bad.unique()))

#rereading sheet and converting any missing-value markers found
sheets = pd.read_excel('Challenge_Project_A/velocita_tyre_compounds.xlsx', sheet_name=['blends', 'track_tests', 'candidates'], na_values=['n/a','-','missing'])
blends, tests, candidates = sheets['blends'], sheets['track_tests'], sheets['candidates']

#removing approx symbol in Tg_measured_C column
Tg_measured_C = blends['Tg_measured_C'].astype(str).str.strip()
Tg_measured_C = Tg_measured_C.str.replace('~', '', regex=False) 
blends['Tg_measured_C'] = pd.to_numeric(Tg_measured_C, errors='coerce')

#converting decimal commas to points for fraction columns
for col in ['w_SBR23', 'w_SBR40','w_BR','w_NR','w_resin','w_oil']:
    values = blends[col].astype(str).str.strip()
    values = values.str.replace(',','.',regex=False)
    blends[col] = pd.to_numeric(values, errors='coerce')

#checking all columns now have the expected dtype
blends.info()

#checking minmax values for magic number entries now object columns have been converted to floats
blends.describe().round(3)

#removing 999 and -999
blends = blends.replace([-999,999], np.nan)

#checking for any entries that are exact duplicates
print('exact duplicates:', blends.duplicated().sum())

#dropping exact duplicates and checking if entries are now unique
blends = blends.drop_duplicates().reset_index(drop=True)
print('rows left:', len(blends), '  blend_id unique:', blends['blend_id'].is_unique)

#checking for near duplicates that share the same id
near = blends[blends.duplicated(subset='blend_id', keep=False)].sort_values('blend_id')
print('rows sharing a blend_id with another row:', len(near))

#inspecting near duplicate rows
near

#Measured Tg differs slightly, everything else agrees. Looks like repeated measurements, replace with one data point with mean Tg
other_cols = [col for col in blends.columns if col not in ['Tg_measured_C']]
agg_dict = {
    **{col: 'first' for col in other_cols},
    'Tg_measured_C': 'mean'}
blends= blends.groupby(
    other_cols,
    as_index=False,
    dropna=False).agg(agg_dict)
print('is blend_id unique now?', blends['blend_id'].is_unique)

#checking operators
print(blends['operator'].value_counts())
operator = blends['operator'].str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
print('after normalising:', sorted(operator.unique()))

#creating dictionary
canonical = {
    'a. rossi': 'A. Rossi', 'a.rossi': 'A. Rossi',
    'b chen': 'B. Chen', 'b. chen': 'B. Chen',
    'c. okafor': 'C. Okafor', 
    'd. patel': 'D. Patel'}

#normalising all operators
blends['operator'] = operator.map(canonical)
print('unmapped entries:', blends['operator'].isna().sum())
print(blends['operator'].value_counts())

#checking for impossible values
blends.describe().round(3)

#inspecting rows with negative fractions or fractions greater than one
fractions = ['w_SBR23','w_SBR40','w_BR','w_NR','w_resin','w_oil']
negative = (blends[fractions] < 0).any(axis=1) 
over_one = (blends[fractions] > 1).any(axis=1)                       
print('negative fraction:        ', negative.sum())
print('fraction greater than one:', over_one.sum())
blends.loc[negative | over_one, ['blend_id'] + fractions ]

#fractions do not add to one even after dropping ones and negative signs, correct composition cannot be recovered, mark compostitions as missing
blends.loc[negative, fractions] = np.nan
blends.loc[over_one, fractions] = np.nan

#checking for any remaining rows where composition does not add to one
total = blends[fractions].sum(axis=1)                            
bad_sum = (total - 1.0).abs() > 0.0001                         
bad_sum = bad_sum & blends[fractions].notna().all(axis=1)
print('invalid total:', bad_sum.sum())  
blends.loc[bad_sum, ['blend_id'] + fractions]

#marking row with invalid total as missing composition
blends.loc[bad_sum, fractions] = np.nan

#checking Tg distribution with boxplot
fig, ax = plt.subplots(figsize=(7, 2.5))
ax.boxplot(blends['Tg_measured_C'].dropna(), orientation='horizontal', widths=0.5)
ax.set_xlabel('Tg [C]')
ax.set_yticks([])
plt.show()

#cluster of outliers much higher than the rest of the values, some Tg's recorded in kelvin, converting to celsius
kelvin = blends['Tg_measured_C'] > 150
blends.loc[kelvin, ['Tg_measured_C']] -= 273.15

#rechecking distribution
fig, ax = plt.subplots(figsize=(7, 2.5))
ax.boxplot(blends['Tg_measured_C'].dropna(), orientation='horizontal', widths=0.5)
ax.set_xlabel('Tg [C]')
ax.set_yticks([])
plt.show()

#investigating remaining outliers
high_blends = blends[blends['Tg_measured_C'] > -30]
high_blends.describe().round(3)

#comparing composition to non outliers
typical_blends = blends[blends['Tg_measured_C'] < -30]
typical_blends.describe().round(3)

#investigating Tg with change in w_resin and w_SBR40
fig, ax = plt.subplots(figsize=(7, 4))
sc = ax.scatter(blends['w_resin'], blends['w_SBR40'], c=blends['Tg_measured_C'], cmap='viridis', s=18)
ax.scatter(high_blends['w_resin'], high_blends['w_SBR40'], facecolors='none', edgecolors='#c8102e', s=120, label='Tg > -30')
ax.set_xlabel('w_resin')
ax.set_ylabel('w_SBR40')
fig.colorbar(sc, ax=ax, label='Tg [C]')
ax.legend(frameon=False)
plt.show()

#no outliers removed, clear trend of Tg with composition

#checking for redundant columns
numeric = blends.select_dtypes(include='number')
corr = numeric.corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
ax.set_title('correlation matrix of the numerical columns')
plt.show()

#mixer_temp_c and mixer_temp_F have correlation of one. Tg_measured_C and dsc_onset_C have correlation of one

#investigating Tg_measured_C and dsc_onset_C
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(blends['Tg_measured_C'], blends['dsc_onset_C'], s=14, color='#1f2a44')
ax.plot([-100, 0], [-100, 0], 'r--', label='y = x')
ax.set_xlabel('Tg_measured_C')
ax.set_ylabel('dsc_onset_C')
ax.legend(frameon=False)
plt.show()

#dropping bookkeeping columns
blends = blends.drop(columns=['blend_id','operator','date_mixed'])

#dropping mixer_temp_F for redundancy with mixer_temp_C and dsc_onset_C to prevent leakage
blends = blends.drop(columns=['mixer_temp_F','dsc_onset_C'])
print(blends.columns.tolist())

#checking missing values
print(blends.isna().sum())
print(f'rows with at least one missing value: {blends.isna().any(axis=1).sum()} of {len(blends)}')

#dropping rows with missing Tg (these are the targets)
n_before = len(blends)
blends = blends.dropna(subset=['Tg_measured_C'])
print(f'dropped {n_before - len(blends)} rows with missing Tg')

#checking again
print(blends.isna().sum())
print(f'rows with at least one missing value: {blends.isna().any(axis=1).sum()} of {len(blends)}')

#dropping rows with missing composition
n_before = len(blends)
blends = blends.dropna(subset=fractions)
print(f'dropped {n_before - len(blends)} rows with missing compositions')

#checking again
print(blends.isna().sum())
print(f'rows with at least one missing value: {blends.isna().any(axis=1).sum()} of {len(blends)}')

#only 5% with missing data, dropping all instead of imputing
n_before = len(blends)
blends = blends.dropna(subset=['filler_phr','cure_time_min'])
print(f'dropped {n_before - len(blends)} rows with missing values')
print(blends.isna().sum())
print(f'rows with at least one missing value: {blends.isna().any(axis=1).sum()} of {len(blends)}')

#resetting index 
blends=blends.reset_index(drop=True)

#final check of data
blends.info()

#writing to excel
blends.to_excel('Challenge_Project_A/cleaned_velocita_tyre_compounds.xlsx', index=False)