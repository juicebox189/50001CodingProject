import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class Preprocessor:
    def __init__(self, fname: str, **kwargs):
        self.raw = pd.read_excel(fname, **kwargs)
        self.data = self.raw.copy()

    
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


class Cleaning(Preprocessor):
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
            s = s.str.replace(unit, '', regex=False) # Remove specified units
        s = s.str.replace(',', '.', regex=False)
        return pd.to_numeric(s, errors='coerce') # Convert to numeric, coercing errors to NaN

    def convert_angstrom_to_pm(self, column: str, threshold: float = 50.0): # Convert Angstroms to picometers by comparing to threshold value
        if column in self.data.columns:
            mask = self.data[column] < threshold
            count = mask.sum()
            if count > 0:
                self.data.loc[mask, column] = self.data.loc[mask, column] * 100.0
        return self.data

    def repair_from_elements(self, elements_df: pd.DataFrame): # Convert element properties from reference sheet to fill missing values in the main dataset
        el_map = elements_df.set_index('element')

        lookups = {
            'r_solvent_pm': ('solvent', 'radius_pm'),
            'chi_solvent': ('solvent', 'electronegativity'),
            'valence_solvent': ('solvent', 'valence'),
            'G_solvent_GPa': ('solvent', 'shear_modulus_GPa'),
            'Tm_solvent_K': ('solvent', 'melting_point_K'),
            'density_solvent_g_cm3': ('solvent', 'density_g_cm3'),
            'r_solute_pm': ('solute', 'radius_pm'),
            'chi_solute': ('solute', 'electronegativity'),
            'valence_solute': ('solute', 'valence'),
        }

        for col, (key_col, ref_col) in lookups.items(): # Repair missing values in the main dataset by mapping from the reference sheet based on element properties
            if col in self.data.columns and key_col in self.data.columns:
                n_missing = self.data[col].isna().sum()
                if n_missing > 0:
                    repaired = self.data[key_col].map(el_map[ref_col])
                    self.data[col] = self.data[col].fillna(repaired)
                    n_after = self.data[col].isna().sum()
                    print(f"{col}: repaired {n_missing - n_after} missing value(s) from elements sheet")
        return self.data

    def clean_duplicates(self, subset: str = None): # Remove duplicate rows
        self.data = self.data.drop_duplicates()
        if subset is not None and subset in self.data.columns:
            near = self.data[self.data.duplicated(subset=subset, keep=False)].sort_values(subset)
            if not near.empty:
                print(f"Found {len(near)} near-duplicate rows sharing '{subset}':")
                print(near[[subset, 'solvent', 'solute', 'solute_at_pct', 'solid_solution', 'strength_increase_MPa']])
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
        elements_df: pd.DataFrame = None,
        angstrom_col: str = None,
        average_dups: bool = False,

    ):
        self.clean_missing(markers)

        if categories_map:
            for col, mapping in categories_map.items():
                if col in self.data.columns:
                    self.clean_categories(column=col, mapping=mapping)

        self.clean_numeric(numeric, units=units)

        if angstrom_col is not None:
            self.convert_angstrom_to_pm(angstrom_col)

        if elements_df is not None:
            self.repair_from_elements(elements_df)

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

FNAME = 'Challenge_Project_B/velodrome_alloys.xlsx'
MISSING_MARKERS = ['', ' ', 'N/A', 'NA', 'n/a', 'na', 'null', 'None', '-', '?', '--', 'missing']

STRUCTURE_MAP = {
    'fcc': 'FCC', 'bcc': 'BCC', 'hcp': 'HCP',
    'dia': 'DIA', 'tet': 'TET', 'cub': 'CUB',
}
SOLID_SOLUTION_MAP = {
    'yes': 1, 'y': 1, '1': 1, 'single phase': 1, 'true': 1,
    'no': 0, 'n': 0, '0': 0, 'two-phase': 0, 'false': 0,
}

NUMERIC_COLS = [
    'solute_at_pct', 'r_solvent_pm', 'chi_solvent', 'valence_solvent',
    'r_solute_pm', 'chi_solute', 'valence_solute', 'G_solvent_GPa',
    'Tm_solvent_K', 'density_solvent_g_cm3', 'anneal_T_C',
    'strength_increase_MPa', 'qc_strength_check_MPa', 'r_solute_A',
]

elements_df = pd.read_excel(FNAME, sheet_name='elements') # Reference sheet

p_samples = Cleaning(FNAME, sheet_name='samples') # Samples sheet
p_samples.clean(
    target='solid_solution',
    markers=MISSING_MARKERS,
    numeric=NUMERIC_COLS,
    angstrom_col='r_solute_pm',
    elements_df=elements_df,
    categories_map={
        'solid_solution': SOLID_SOLUTION_MAP,
        'structure_solvent': STRUCTURE_MAP,
        'structure_solute': STRUCTURE_MAP,
    },
    ranges={'solute_at_pct': (0, 100)},
    id_column='sample_id',
    drop_cols=['qc_strength_check_MPa', 'r_solute_A', 'furnace_id', 'supplier', 'date_tested', 'anneal_T_C'],
    # average_dups=True,
    # impute_cols=['solute_at_pct'], 
    # impute_strategy='median',
)
leaks, redundant = p_samples.suspicious_columns(target='solid_solution')
print("Samples leaks:", leaks, "| redundant:", redundant)

# p_cand = CleaningPreprocessor(FNAME, sheet_name='candidates') # Candidates sheet
# p_cand.clean(
#     markers=MISSING_MARKERS,
#     numeric=[c for c in NUMERIC_COLS if c in pd.read_excel(FNAME, sheet_name='candidates', nrows=0).columns],
#     angstrom_col='r_solute_pm',
#     elements_df=elements_df,
#     categories_map={
#         'structure_solvent': STRUCTURE_MAP,
#         'structure_solute': STRUCTURE_MAP,
#     },
#     ranges={'solute_at_pct': (0, 100)},
#     id_column='candidate_id',
# )

#Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#Pipelines
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#Splitting and cross-validation
from sklearn.model_selection import train_test_split

#Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier

#Adding engineered features

features = p_samples.data.copy()

features['r_diff'] = (abs(features['r_solute_pm'] - features['r_solvent_pm'])/ features['r_solvent_pm']) 
features['chi_diff'] = (abs(features['chi_solute'] - features['chi_solvent']))
features['valence_diff'] = (abs(features['valence_solute'] - features['valence_solvent']))
features['structure_match'] = (features['structure_solute'] == features['structure_solvent']).astype(int)

def create_preprocessor(self):

    numerical_features = self.select_dtypes(
        include=['int64', 'float64']
    ).columns.tolist()

    categorical_features = self.select_dtypes(
        include=['str']
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('numerical', numerical_pipeline, numerical_features),
        ('categorical', categorical_pipeline, categorical_features)
    ])

    return preprocessor

TARGET = 'solid_solution'

x = features.drop(columns=[TARGET])
y = features[TARGET].values.ravel()

X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y)  

MODELS = {
    'logistic_regression': LogisticRegression(
        max_iter=2000,
        class_weight='balanced'
    ),

    'random_forest': RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ),
    'svm': svm.SVC(
        kernel='rbf', 
        C=1.0, 
        gamma='scale'
    ),
    'k_neighbours': KNeighborsClassifier(
        n_neighbors=5
    )
} 

def create_model(X_train, y_train, inputs, model_type, models=MODELS):
    model = Pipeline([
    ('preprocessor', create_preprocessor(X_train[inputs])),
    ('classifier', models[model_type])
    ])
    return model.fit(X_train[inputs], y_train)

ORIGINAL_FEATURES = ['r_solvent_pm', 'structure_solvent', 'chi_solvent', 'valence_solvent', 
            'r_solute_pm', 'structure_solute', 'chi_solute', 'valence_solute', 'solute_at_pct',
            'G_solvent_GPa', 'Tm_solvent_K', 'density_solvent_g_cm3']
ALL_FEATURES = ['r_solvent_pm', 'structure_solvent', 'chi_solvent', 'valence_solvent', 
            'r_solute_pm', 'structure_solute', 'chi_solute', 'valence_solute', 'solute_at_pct',
            'G_solvent_GPa', 'Tm_solvent_K', 'density_solvent_g_cm3',
            'r_diff', 'chi_diff', 'valence_diff', 'structure_match']

logistic_model_original = create_model(X_train, y_train, inputs=ORIGINAL_FEATURES, model_type='logistic_regression')
logistic_model_original.score(X_test, y_test)

logistic_model_all = create_model(X_train=X_train, y_train=y_train, inputs=ALL_FEATURES, model_type='logistic_regression')
logistic_model_all.score(X_test, y_test)

random_forest_model_all = create_model(X_train=X_train, y_train=y_train, inputs=ALL_FEATURES, model_type='random_forest')
random_forest_model_all.score(X_test, y_test)

svm_model_all = create_model(X_train=X_train, y_train=y_train, inputs=ALL_FEATURES, model_type='svm')
svm_model_all.score(X_test, y_test)

k_neighbours_model_all = create_model(X_train=X_train, y_train=y_train, inputs=ALL_FEATURES, model_type='k_neighbours')
k_neighbours_model_all.score(X_test, y_test)

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from sklearn.metrics import make_scorer, f1_score

f1_scorer = make_scorer(
    f1_score,
    zero_division=0)

cv= StratifiedKFold(5, shuffle=True, random_state=0)

GRID = {'classifier__C': np.logspace(-1, 3, 9), 'classifier__gamma': np.logspace(-3, 1, 9)}
GRID = {'classifier__C': np.logspace(-1, 3, 9)}

search = GridSearchCV(random_forest_model_all, GRID, cv= cv, scoring=f1_scorer)
search.fit(X_train, y_train)
print('best parameters:', search.best_params_)
print(f'best CV f1: {search.best_score_:.3f}')

from sklearn.metrics import classification_report, confusion_matrix

# Standalone model
y_pred = search.predict(X_test)

print("Model:")
print(classification_report(y_test, y_pred, zero_division=0))

print(confusion_matrix(y_test, y_pred))
