import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PreprocessingA import CleaningPreprocessor
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    max_error,
    median_absolute_error
)

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV

from sklearn.model_selection import RandomizedSearchCV

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / 'modellingplots'
OUT_DIR.mkdir(exist_ok=True)

FNAME = 'velocita_tyre_compounds.xlsx'
MISSING_MARKERS = ['', ' ', 'N/A', 'NA', 'n/a', 'na', 'null', 'None', '-', '?', '--', 'missing',
                   -999, -999.0, '-999', '-999.0', 999, 999.0, '999', '999.0']
W_COLS = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil']

p_blends = CleaningPreprocessor(FNAME, sheet_name='blends') # Blend sheet
p_blends.clean(
    target='Tg_measured_C',
    markers=MISSING_MARKERS,
    numeric=[
        'w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil',
        'filler_phr', 'cure_time_min', 'mixer_temp_C', 'Tg_measured_C',
    ],
    kelvin_thresholds={'Tg_measured_C': 100},
    ranges={
        'w_SBR23': (0, 1), 'w_SBR40': (0, 1), 'w_BR': (0, 1),
        'w_NR': (0, 1), 'w_resin': (0, 1), 'w_oil': (0, 1),
    },
    id_column='blend_id',
    drop_cols=['dsc_onset_C', 'mixer_temp_F', 'operator', 'date_mixed'],
    average_dups=True,
    impute_strategy='median',
    mass_cols=W_COLS,
    mass_tol=0.01
)
leaks, redundant = p_blends.suspicious_columns(target='Tg_measured_C')

print("Blends shape:", p_blends.data.shape, "| leaks:", leaks, "| redundant:", redundant)

p_tests = CleaningPreprocessor(FNAME, sheet_name='track_tests') # Track Tests sheet
p_tests.clean(
    target='race_usable',
    markers=MISSING_MARKERS,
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
leaks, redundant = p_tests.suspicious_columns(target='race_usable')
print("Track tests shape:", p_tests.data.shape, "| leaks:", leaks, "| redundant:", redundant)

valid_ids = p_blends.data['blend_id'].dropna()
p_tests.data = p_tests.data[p_tests.data['blend_id'].isin(valid_ids)].copy()

p_cand = CleaningPreprocessor(FNAME, sheet_name='candidates') # Race Usable sheet
p_cand.clean(
    markers=MISSING_MARKERS,
    numeric=[
        'w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil',
        'filler_phr', 'cure_time_min', 'mixer_temp_C', 'T_tread_C',
    ],
    ranges={
        'w_SBR23': (0, 1), 'w_SBR40': (0, 1), 'w_BR': (0, 1),
        'w_NR': (0, 1), 'w_resin': (0, 1), 'w_oil': (0, 1),
        'T_tread_C': (20, 200),
    },
    id_column='blend_id',
)
print("Candidates shape:", p_cand.data.shape)


# dropping rows that give a overall weight% that is not 1

w_cols = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil']
extra_cols = ['filler_phr', 'cure_time_min', 'mixer_temp_C']

blends_clean = p_blends.data.copy()

X_COLS = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil', 'filler_phr', 'cure_time_min', 'mixer_temp_C']
# Set X and y

X = blends_clean[X_COLS] #2D
y = blends_clean['Tg_measured_C'] #1D

# Checking if any remaining NaN values

print("X NaNs:", X.isna().sum().to_dict())
print("y NaNs:", y.isna().sum())
print("Any bad IDs left:", set(X.index).intersection({21, 70, 81, 184, 325}))

# Regression Modelling 

n_rows = len(blends_clean)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Comparing 3 models: linear (ridge), non-linear & dummy baseline

models = {
    'lin_reg_ridge': Ridge().fit(X_train, y_train),
    'rf': RandomForestRegressor(random_state=2) #double check this 
}

# For ridge, tune for best alpha

cv = KFold(n_splits=5, shuffle=True, random_state=1)

ridge_m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 4, 9), cv=cv))
ridge_m.fit(X_train, y_train)
ridge = ridge_m[-1]

print('Ridge Best alpha:', ridge.alpha_)


# For RandomForest, tune for best max_depth and n_estimators (maybe also min_samples_leaf, min_samples_split, max_features)

rf_param = {
    'n_estimators' : np.arange(50, 300, 50),
    'max_depth' : [None, 10, 20, 30],
    'min_samples_leaf' : [2, 5, 10],
    'min_samples_split' : [2, 5, 10] 
}

random_search = RandomizedSearchCV(
    estimator=models['rf'],
    param_distributions=rf_param,
    n_iter=50,  
    scoring='neg_root_mean_squared_error',
    cv=cv,      # originally you wrote 5, but cv makes more sense  
    verbose=1,
    random_state=2,
    n_jobs=-1 ,
    error_score='raise' 
)

random_search.fit(X_train, y_train)

dummy_m = DummyRegressor(strategy='mean')
dummy_m.fit(X_train, y_train)

print("Best Random Forest Parameters:", random_search.best_params_)
fitted_rf_model = random_search.best_estimator_

# Models after hyperparameter tuning

plot_models = {
    'ridge_tuned': ridge_m,
    'rf_tuned': fitted_rf_model,
    'dummy_mean' : dummy_m
}

print(f'Ridge Test R^2: {ridge_m.score(X_test, y_test):.3f}')
print(f'RF Test R^2: {fitted_rf_model.score(X_test, y_test):.3f}')
print(f'Dummy Test R^2: {dummy_m.score(X_test, y_test):.3f}')

# Metrics: one in units of y, one unitless
print('Accuracy report:')
for name, model in plot_models.items():
    r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2')
    rmse = -cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_root_mean_squared_error')
    print(f'{name:18s}  R2 = {r2.mean():.3f} +/- {r2.std():.3f}   RMSE = {rmse.mean():5.1f} +/- {rmse.std():4.1f} °C')
    # not true yet: (5-fold CV on the {n_rows}-row dataset, scaler and model in one pipeline, hyperparameters chosen by grid search inside the training folds) 


# Report Parity Plot and Residual Plot for each regression model

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for j, (name, model) in enumerate(plot_models.items()):
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max()) # I fixed the limits so they account for negative values
    pad = 0.05 * (hi - lo)
    lims = [lo - pad, hi + pad]

    # parity plots
    ax = axes[0, j]
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.plot(y_test, y_pred, 'o', ms=5, alpha=0.7)
    ax.plot(lims, lims, 'k--', label='perfect prediction')
    ax.set_xlabel('true temperature [°C]'); ax.set_ylabel('predicted temperature [°C]')
    ax.set_title(f'{name}: parity plot, RMSE = {root_mean_squared_error(y_test, y_pred):.1f} °C')
    ax.legend()


    # residual plots
    ax = axes[1, j]
    ax.plot(y_pred, residuals, 'o', ms=5, alpha=0.7)
    ax.axhline(0, color='k', lw=1)
    ax.set_xlabel('predicted temperature [°C]'); ax.set_ylabel('residual [°C]')
    ax.set_title(f'{name}: residual plot')
fig.tight_layout()
fig.savefig(OUT_DIR / 'residual_plot.png', dpi=150)
plt.close(fig)