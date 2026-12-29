import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class Preprocessor:
    def __init__(self, fname: str, **kwargs):
        self.raw = pd.read_excel(fname, **kwargs)
        self.data = self.raw.copy()

    def encode(self, kind: str, column: str):
        if kind not in ('label', 'onehot'):
            raise ValueError(f"Invalid encoder type: {kind}. Must be 'label' or 'onehot'.")

        if kind == 'label': # Holds a key for each category and maps it to an integer
            categories = self.data[column].dropna().unique()
            cat_map = {cat: i for i, cat in enumerate(categories)}
            new = self.data[column].map(cat_map).to_frame()

        elif kind == 'onehot': # Creates a new column for each category, with 1 if the row is in that category and 0 otherwise
            categories = self.data[column].dropna().unique()
            new = pd.DataFrame(index=self.data.index)
            for cat in categories:
                new[cat] = (self.data[column] == cat).astype(int)

        return new

    def scale(self, kind: str):
        if kind not in ('strd', 'minmax'):
            raise ValueError(f"Invalid scaler type: {kind}. Must be 'strd' or 'minmax'.")

        num = self.data.select_dtypes(include="number")
        if kind == 'strd': # Z-score scaling
            std = num.std().replace(0, np.nan)
            return (num - num.mean()) / std
        else: # Min-max scaling
            denom = (num.max() - num.min()).replace(0, np.nan)
            return (num - num.min()) / denom

    def plot(self, x: str, y: str, c: str = 'b'):
        fig, ax = plt.subplots()
        ax.plot(self.data[x], self.data[y], f'{c}x', label='data')
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.legend()
        return fig, ax

    def distance(self, index_1: int, index_2: int) -> float:
        num = self.data.select_dtypes(include="number")
        return float(np.sqrt(np.sum((num.iloc[index_1] - num.iloc[index_2]) ** 2)))


class CleaningPreprocessor(Preprocessor):
    def __init__(self, fname: str, **kwargs):
        super().__init__(fname, **kwargs)

    def clean_missing(self, markers: list): # Values matching with associated markers will be replaced with NaN
        self.data = self.data.replace(markers, np.nan)
        return self.data

    def clean_numeric(self, columns: list, units: list = None): # Convert columns to numeric, replacing non-numeric values with NaN
        for col in columns:
            if col in self.data.columns:
                self.data[col] = self._convert_to_number(self.data[col], units=units)
        return self.data

    def _convert_to_number(self, column, units: list = None): # Standardizing numeric values
        s = column.astype(str).str.strip() # Convert to string and remove leading/trailing whitespace
        s = s.str.replace('~', '', regex=False)
        for unit in (units or []):
            s = s.str.replace(unit, '', regex=False)
        s = s.str.replace(',', '.', regex=False)
        return pd.to_numeric(s, errors='coerce') # Convert to numeric, coercing errors to NaN

    def convert_kelvin_to_celsius(self, columns_thresholds: dict): # Convert Kelvin to Celsius by comparing to threshold value
        for col, threshold in columns_thresholds.items():
            if col in self.data.columns:
                mask = self.data[col] > threshold
                count = mask.sum()
                if count > 0:
                    self.data.loc[mask, col] = self.data.loc[mask, col] - 273.15
                    print(f"{col}: converted {count} Kelvin value(s) (> {threshold}) to Celsius")
        return self.data

    def clean_duplicates(self, subset: str = None): # Remove duplicate rows
        self.data = self.data.drop_duplicates()
        if subset is not None and subset in self.data.columns:
            near = self.data[self.data.duplicated(subset=subset, keep=False)].sort_values(subset)
            if not near.empty:
                print(f"Found {len(near)} near-duplicate rows sharing '{subset}':")
                print(near)
        return self.data

    def clean_categories(self, column: str, mapping: dict): # Normalize and map categorical values to a standard format
        mapping = mapping.get(column, mapping) if column in mapping else mapping
        mapping = {str(k).strip().lower(): v for k, v in mapping.items()}

        original = self.data[column].copy()
        normalised = (
            original.astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        self.data[column] = normalised.map(mapping)

        unmapped = sorted(set(normalised.dropna()) - set(mapping.keys()))
        if unmapped:
            raise ValueError(f"Unmapped values in {column}: {unmapped}")

        changed = (
            original.astype(object).fillna("__MISSING__")
            != self.data[column].astype(object).fillna("__MISSING__")
        ).sum()
        print(f"{column}: mapped and normalized {changed} value(s)")
        print(f"unique {column} values:", sorted(self.data[column].dropna().unique()))
        return self.data

    def clean_impossible(self, column: str, low: float, high: float): # Remove impossible values in a column
        if column in self.data.columns:
            self.data.loc[self.data[column] < low, column] = np.nan
            self.data.loc[self.data[column] > high, column] = np.nan
        return self.data

    def average_duplicates(self, id_column: str): # Average duplicate rows based on a specified column
        if id_column is not None and id_column in self.data.columns:
            num_cols = self.data.select_dtypes(include="number").columns.tolist()
            other_cols = [c for c in self.data.columns if c not in num_cols and c != id_column]
            agg = {c: 'mean' for c in num_cols}
            agg.update({c: 'first' for c in other_cols})
            before = len(self.data)
            self.data = self.data.groupby(id_column, as_index=False).agg(agg)
            print(f"{id_column}: averaged duplicates ({before} -> {len(self.data)} rows)")
        return self.data

    def impute_missing(self, strategy: str = 'median'): # Impute missing values in specified columns using the median
        num_cols = self.data.select_dtypes(include="number").columns
        for col in num_cols:
            n_missing = self.data[col].isna().sum()
            if n_missing > 0:
                fill_val = self.data[col].median() if strategy == 'median' else self.data[col].mean()
                self.data[col] = self.data[col].fillna(fill_val)
                print(f"{col}: imputed {n_missing} missing value(s) with {strategy} ({fill_val:.4f})")
        return self.data

    def clean(
        self,
        markers: list,
        numeric: list,
        ranges: dict = None,
        categories_map: dict = None,
        target: str = None,
        id_column: str = None,
        units: list = None,
        drop_cols: list = None,
        kelvin_thresholds: dict = None,
        average_dups: bool = False,
        impute_strategy: str = None,
    ):
        self.clean_missing(markers)

        if categories_map:
            for col, mapping in categories_map.items():
                if col in self.data.columns:
                    self.clean_categories(column=col, mapping=mapping)

        self.clean_numeric(numeric, units=units)

        if kelvin_thresholds:
            self.convert_kelvin_to_celsius(kelvin_thresholds)

        self.clean_duplicates(subset=id_column)

        if ranges:
            for col, (low, high) in ranges.items():
                self.clean_impossible(column=col, low=low, high=high)

        if drop_cols:
            existing = [c for c in drop_cols if c in self.data.columns]
            self.data = self.data.drop(columns=existing)

        if target is not None:
            self.data = self.data.dropna(subset=[target])

        if average_dups and id_column is not None:
            self.average_duplicates(id_column)

        if impute_strategy is not None:
            self.impute_missing(strategy=impute_strategy)

        return self.data

    def suspicious_columns(self, target: str, threshold: float = 0.98): # Identify columns that are highly correlated with the target or each other (indicates data leakage or redundancy)
        numeric = self.data.select_dtypes(include="number")
        if target not in numeric.columns:
            raise ValueError(f"Target '{target}' is not numeric")

        correlation = numeric.corr()
        input_columns = [col for col in numeric.columns if col != target]

        leaks = [col for col in input_columns if abs(correlation.loc[col, target]) > threshold]
        redundant = [
            (col_1, col_2)
            for i, col_1 in enumerate(input_columns)
            for col_2 in input_columns[i + 1:]
            if abs(correlation.loc[col_1, col_2]) > threshold
        ]
        return leaks, redundant


FNAME = 'velocita_tyre_compounds.xlsx'
MISSING_MARKERS = ['', ' ', 'N/A', 'NA', 'n/a', 'na', 'null', 'None', '-', '?', '--', 'missing']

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

# Checking sums of weight % across each row

w_cols = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil']

def check_row_sums(df, cols=w_cols, tol=1e-2): 
    s = df[cols].sum(axis=1) 
    err = (s - 1.0).abs() 
    bad = df.loc[err > tol, cols].assign(w_sum=s[err > tol], abs_err=err[err > tol]) 

    print(
        f"rows={len(df)} | min={s.min():.4f} | median={s.median():.4f} | "
        f"max={s.max():.4f} | off by >{tol}: {len(bad)}"
    )
    return s, bad

print('blends:')
s_blends, bad_blends = check_row_sums(p_blends.data)
print('candidates:')
s_cand, bad_cand = check_row_sums(p_cand.data)

print(bad_blends)

# to check blend_id
bad_ids = p_blends.data.loc[bad_blends.index, 'blend_id']
print(bad_blends.assign(blend_id=bad_ids)[['blend_id', 'w_sum', 'abs_err']])

# Inspect the raw sheet rows for those blend_ids before cleaning/averaging
raw_blends = pd.read_excel(FNAME, sheet_name='blends')
print(raw_blends[raw_blends['blend_id'].isin(bad_ids)].sort_values('blend_id'))

# make a copy removing the 5 rows
blends_clean = p_blends.data.drop(index=bad_blends.index).copy()

# Quick check: confirm the 5 rows are gone and remaining row sums are clean
print("Before:", len(p_blends.data), "\nAfter:", len(blends_clean))
s_after, bad_after = check_row_sums(blends_clean)



import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compare_composition_models(df_X, y, w_cols, extra_cols=None, cv=None, random_state=0):
    extra_cols = list(extra_cols) if extra_cols else []
    if cv is None:
        cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    num_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    def make_pipe(cols, estimator):
        ct = ColumnTransformer([("num", clone(num_prep), cols)], remainder="drop")
        return Pipeline([("prep", ct), ("model", estimator)])

    candidates = {
        "dummy_mean": (make_pipe(w_cols + extra_cols, DummyRegressor(strategy="mean")), None),
        "ols_all_w": (make_pipe(w_cols + extra_cols, LinearRegression()), None),
        "ridge_all_w": (
            make_pipe(w_cols + extra_cols, Ridge()),
            {"model__alpha": np.logspace(-3, 3, 25)},
        ),
    }

    for drop_col in w_cols:
        kept_w = [c for c in w_cols if c != drop_col]
        cols = kept_w + extra_cols
        candidates[f"ols_drop_{drop_col}"] = (make_pipe(cols, LinearRegression()), None)
        candidates[f"ridge_drop_{drop_col}"] = (
            make_pipe(cols, Ridge()),
            {"model__alpha": np.logspace(-3, 3, 25)},
        )

    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    rows = []
    for name, (pipe, param_grid) in candidates.items():
        if param_grid is None:
            scores = cross_validate(pipe, df_X, y, cv=cv, scoring=scoring)
            best_alpha = np.nan
        else:
            inner_cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="neg_root_mean_squared_error",
            )
            scores = cross_validate(search, df_X, y, cv=cv, scoring=scoring)
            search.fit(df_X, y)
            best_alpha = search.best_params_["model__alpha"]

        rmse = -scores["test_rmse"]
        mae = -scores["test_mae"]
        r2 = scores["test_r2"]
        rows.append({
            "setup": name,
            "best_alpha": best_alpha,
            "rmse_mean": rmse.mean(),
            "rmse_std": rmse.std(),
            "mae_mean": mae.mean(),
            "r2_mean": r2.mean(),
        })

    return pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True)

# sum to one model comparison

# shuffle data & cut into 5 equal parts

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

w_cols = ['w_SBR23', 'w_SBR40', 'w_BR', 'w_NR', 'w_resin', 'w_oil']
extra_cols = ['filler_phr', 'cure_time_min', 'mixer_temp_C']

cv_tg = KFold(n_splits=5, shuffle=True, random_state=0)

results_tg = compare_composition_models(
    df_X=blends_clean,
    y=blends_clean['Tg_measured_C'],
    w_cols=w_cols,
    extra_cols=extra_cols,
    cv=cv_tg,
    random_state=0,
)
print(results_tg.to_string(index=False))