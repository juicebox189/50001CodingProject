import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt

import sklearn
#Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#Pipelines
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#Models
from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn import svm
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor, DummyClassifier

#Cross-validation and hyper-parameter tuning
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import (f1_score, r2_score, mean_absolute_error, mean_squared_error,
                             classification_report, confusion_matrix,
                             roc_curve, auc, precision_recall_curve,average_precision_score)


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

    def convert_decimal_to_percent(self, column: str): # Convert decimal atm pct to percentage
        if column in self.data.columns:
            mask = self.data[column].apply(lambda x: len(str(x).split('.')[1]) > 2 if '.' in str(x) else False)
            count = mask.sum()
            if count > 0:
                self.data.loc[mask, column] *= 100.0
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
        atm_pct_col: str = None,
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

        if atm_pct_col is not None:
            self.convert_decimal_to_percent(atm_pct_col)
        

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
    atm_pct_col='solute_at_pct',
    elements_df=elements_df,
    categories_map={
        'solid_solution': SOLID_SOLUTION_MAP,
        'structure_solvent': STRUCTURE_MAP,
        'structure_solute': STRUCTURE_MAP,
    },
    ranges={'solute_at_pct': (0, 100)},
    id_column='sample_id',
    drop_cols=['qc_strength_check_MPa', 'r_solute_A', 'furnace_id', 'supplier', 'date_tested', 'anneal_T_C'],
    average_dups=True,
    # impute_cols=['solute_at_pct'], 
    # impute_strategy='median',
)
leaks, redundant = p_samples.suspicious_columns(target='solid_solution')
print("Samples leaks:", leaks, "| redundant:", redundant)

p_cand = Cleaning(FNAME, sheet_name='candidates') # Candidates sheet
p_cand.clean(
    markers=MISSING_MARKERS,
    numeric=[c for c in NUMERIC_COLS if c in pd.read_excel(FNAME, sheet_name='candidates', nrows=0).columns],
    angstrom_col='r_solute_pm',
    elements_df=elements_df,
    categories_map={
        'structure_solvent': STRUCTURE_MAP,
        'structure_solute': STRUCTURE_MAP,
    },
    ranges={'solute_at_pct': (0, 100)},
    id_column='candidate_id',
)
CLASSIFICATION_MODELS = {
    'dummy_classifier': {
    'model': DummyClassifier(
        strategy='stratified',
        random_state=42),
    'parameters': {}},

    'logistic_regression': {
        'model': LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            random_state=42),
        'parameters': {
            'classifier__C': [0.01, 0.1, 1, 10, 100]}},

    'random_forest': {
        'model': RandomForestClassifier(
            class_weight='balanced',
            random_state=42),
        'parameters': {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 5, 10],
            'classifier__max_features': ['sqrt', 'log2', 0.5, 1.0]}},

    'svc': {
        'model': svm.SVC(
            kernel='rbf',
            gamma='scale',
            class_weight='balanced',
            random_state=42),
        'parameters': {'classifier__C': [0.01, 0.1, 1, 10, 100, 1000]}},

    'kNN': {
        'model': KNeighborsClassifier(),
        'parameters': {'classifier__n_neighbors': [3, 5, 7, 9]}}}

REGRESSION_MODELS = {
    'dummy_regressor': {
    'model': DummyRegressor(
        strategy='mean'),
    'parameters': {}},

    'linear_regression': {
        'model': LinearRegression(),
        'parameters': {}},

    'elastic_net': {
        'model': ElasticNet(
            max_iter=2000, 
            random_state=42),
        'parameters': {
            'regressor__alpha': [0.01, 0.1, 1, 10, 100],
            'regressor__l1_ratio': [0.1, 0.25, 0.5, 0.75, 0.9]}},

    'kNN': {
        'model': KNeighborsRegressor(),
        'parameters': {
            'regressor__n_neighbors': [3, 5, 7, 9],
            'regressor__weights': ['uniform', 'distance']}},

    'random_forest': {
        'model': RandomForestRegressor(
            random_state=42),
        'parameters': {
            'regressor__n_estimators': [50, 100, 200],
            'regressor__max_depth': [None, 5, 10],
            'regressor__max_features': ['sqrt', 'log2', 0.5, 1.0]}},

    'svr': {
        'model': SVR(
            kernel='rbf',
            gamma = 'scale'),
        'parameters': {
            'regressor__C': [0.1, 1, 10, 100, 1000],
            'regressor__epsilon': [0.01, 0.1, 0.5, 1]}}}

MODELLING_CONFIG = {
    'classification': {
        'models': CLASSIFICATION_MODELS,
        'scoring': 'f1',
        'inner_cv': StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42),
        'outer_cv': StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42),
        'stratify': True,
        'pipeline_step': 'classifier'},

    'regression': {
        'models': REGRESSION_MODELS,
        'scoring': 'neg_mean_absolute_error',
        'inner_cv': KFold(
            n_splits=3,
            shuffle=True,
            random_state=42),
        'outer_cv': KFold(
                    n_splits=5,
                    shuffle=True,
                    random_state=42),
        'stratify': False,
        'pipeline_step': 'regressor'}}

class Modelling:
    def __init__(self, dataset: pd.DataFrame, target: str, inputs: list, purpose: str):
        if purpose not in ('classification', 'regression'):
            raise ValueError("Purpose must be either classification or regression")
        self.target = target
        self.inputs = inputs
        self.purpose = purpose
        self.dataset = dataset.dropna(subset=[target]).copy()
        self.x = self.dataset[inputs]
        self.y = self.dataset[target].values.ravel()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.x,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify = self.y if MODELLING_CONFIG[purpose]['stratify'] else None)
        
        self.results = {}
        self.best_model_type = None
        self.best_model = None

    def create_preprocessor(self):

        numerical_features = self.X_train.select_dtypes(
            include=['number']
        ).columns.tolist()

        categorical_features = self.X_train.select_dtypes(
            include=['object', 'category', 'string']
        ).columns.tolist()

        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())])

        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))])

        return ColumnTransformer([
            ('numerical', numerical_pipeline, numerical_features),
            ('categorical', categorical_pipeline, categorical_features)])

    def create_model(self, model_name: str):
        return Pipeline([
            ('preprocessor', self.create_preprocessor()),
            (MODELLING_CONFIG[self.purpose]['pipeline_step'], MODELLING_CONFIG[self.purpose]['models'][model_name]['model'])])
    
    def tune_model(self, model: Pipeline, model_name: str):
        optimal = GridSearchCV(estimator=model, param_grid=MODELLING_CONFIG[self.purpose]['models'][model_name]['parameters'], scoring=MODELLING_CONFIG[self.purpose]['scoring'], cv=MODELLING_CONFIG[self.purpose]['inner_cv'], n_jobs=-1, refit=True)
        optimal.fit(self.X_train, self.y_train)
        return optimal, optimal.best_params_

    def nested_cv(self, model: Pipeline, model_name: str):
        inner_cv = GridSearchCV(estimator=model, param_grid=MODELLING_CONFIG[self.purpose]['models'][model_name]['parameters'], scoring=MODELLING_CONFIG[self.purpose]['scoring'], cv=MODELLING_CONFIG[self.purpose]['inner_cv'], n_jobs=1, refit=True)
        outer_cv = cross_val_score(inner_cv, self.X_train, self.y_train, scoring=MODELLING_CONFIG[self.purpose]['scoring'], cv=MODELLING_CONFIG[self.purpose]['outer_cv'],n_jobs=-1)
        return outer_cv.mean(), outer_cv.std()

    def compare_model_types(self):

        for model_name in MODELLING_CONFIG[self.purpose]['models']:
            if model_name not in self.results:
                model = self.create_model(model_name)
                mean_score, std_score = self.nested_cv(model, model_name)
                self.results[model_name] = {
                    'mean': mean_score,
                    'std': std_score}

        print(f"\nAll CV {MODELLING_CONFIG[self.purpose]['scoring']} scores:")
        for name, scores in self.results.items():
            print(f"{name}: {scores['mean']:.3f} ± {scores['std']:.3f}")

        best_model_type = max(self.results,key=lambda name: self.results[name]['mean'])
        print(f"\nRecommended model type: {best_model_type}")
        self.best_model_type = best_model_type
        return 

    def classification_plots(self, model: Pipeline):
        y_scores = (model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(self.X_test))
        fpr, tpr, thresholds = roc_curve(self.y_test, y_scores)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot(fpr, tpr, label=f'(AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1],linestyle='--',label='Random classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        plt.show(block=False)
        precision, recall, thresholds = precision_recall_curve(self.y_test, y_scores)
        ap = average_precision_score(self.y_test, y_scores)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot(recall, precision,label=f'(AP = {ap:.3f})')
        ax.plot([0, 1], [1, 0],linestyle='--',label='Random classifier')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        plt.show(block=False)
        return

    def regression_plots(self, model: Pipeline):
        y_pred = model.predict(self.X_test)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(self.y_test, y_pred)
        ax.set_xlabel("Actual increase")
        ax.set_ylabel("Predicted increase")
        ax.plot([self.y_test.min(), self.y_test.max()], [self.y_test.min(), self.y_test.max()], 'k--')
        ax.set_title('Parity Plot')
        plt.show(block=False)
        residuals = self.y_test - y_pred
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(y_pred, residuals)
        ax.set_xlabel("Predicted Values")
        ax.set_ylabel("Residuals")
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1.5)
        ax.set_title('Residual Plot')
        plt.show(block=False)
        return


    def evaluate_model_type(self, model_type: str = None):
        if model_type is None and self.best_model_type is None:
            raise ValueError("No model speficied or stored. Choose a model or run compare_model_types() first.")
        elif model_type is None and self.best_model_type is not None:
            model_type = self.best_model_type

        if model_type not in self.results:
            model = self.create_model(model_type)
            mean_score, std_score = self.nested_cv(model, model_type)
            self.results[model_type] = {
                'mean': mean_score,
                'std': std_score}
        scores = self.results[model_type]

        model = self.create_model(model_type)
        optimised_model, optimised_parameters = self.tune_model(model, model_type)
        self.best_model = optimised_model
   
        feature_names = (optimised_model.best_estimator_.named_steps['preprocessor'].get_feature_names_out())
        coefficients = None
        intercept = None
        if hasattr(optimised_model.best_estimator_[-1], 'coef_'):
            coefficients = pd.DataFrame({
                'Feature': feature_names,
                'Coefficient': optimised_model.best_estimator_[-1].coef_.flatten()})
            intercept = optimised_model.best_estimator_[-1].intercept_
        elif hasattr(optimised_model.best_estimator_[-1], 'feature_importances_'):
            coefficients = pd.DataFrame({
                'Feature': feature_names,
                'Importance': optimised_model.best_estimator_[-1].feature_importances_})

        print(f'\nModel type evaluated: {model_type}')
        print(f"Selected parameters: {optimised_parameters}")
        if coefficients is not None:
            print(f"Chosen coefficients: {coefficients}")
        if intercept is not None:
            print(f"Intercept: {intercept}")    
        print(f"Best tuned CV score: {optimised_model.best_score_:.3f}")
        print(f"Nested CV score: {scores['mean']:.3f} ± {scores['std']:.3f}")

        y_pred = optimised_model.predict(self.X_test)
        if self.purpose == 'classification':
            print("\nClassification report:")
            print(classification_report(self.y_test, y_pred, zero_division=0))
            print("Confusion matrix:")
            print(confusion_matrix(self.y_test, y_pred))
            self.classification_plots(optimised_model)
        elif self.purpose == 'regression':
            mae = mean_absolute_error(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            r2 = r2_score(self.y_test, y_pred)
            print(f'Test MAE: {mae:.3f}')
            print(f'Test RMSE: {rmse:.3f}')
            print(f'Test R²: {r2:.3f}')
            self.regression_plots(optimised_model)
        return

    def predict(self, X: pd.DataFrame, model_type: str = None):
        if model_type is None and self.best_model is None:
                raise ValueError("No fitted model available. Specify which model type to use or run evaluate_model() first")
        elif model_type is None and self.best_model is not None:
            model = self.best_model
        else:
            model = self.create_model(model_type)
            model, parameters = self.tune_model(model, model_type)
        return model.predict(X)

#Adding engineered features

def engineer_features(data):
    dataset = data.copy()
    dataset['r_diff'] = (abs(dataset['r_solute_pm'] - dataset['r_solvent_pm'])/ dataset['r_solvent_pm']) 
    dataset['chi_diff'] = (abs(dataset['chi_solute'] - dataset['chi_solvent']))
    dataset['valence_diff'] = (abs(dataset['valence_solute'] - dataset['valence_solvent']))
    dataset['structure_match'] = (dataset['structure_solute'] == dataset['structure_solvent']).astype(int)

    dataset['size_misfit'] = (dataset['r_diff'] ** 1.5)
    dataset['sqrt_concentration'] = np.sqrt(dataset['solute_at_pct']/100)
    dataset['physical_strengthening'] = (dataset['G_solvent_GPa']* dataset['size_misfit']* dataset['sqrt_concentration'])
    return dataset

ORIGINAL_FEATURES = ['r_solvent_pm', 'chi_solvent', 'valence_solvent', 'structure_solvent', 
                     'r_solute_pm', 'chi_solute', 'valence_solute', 'structure_solute', 
                     'solute_at_pct', 'G_solvent_GPa', 'Tm_solvent_K', 'density_solvent_g_cm3',]
CLASSIFICATION_FEATURES = ['r_diff', 'chi_diff', 'valence_diff', 'structure_match', 'solute_at_pct']
CLASSIFICATION_FEATURES_EXT = ['r_diff', 'chi_diff', 'valence_diff', 'structure_match', 'solute_at_pct',
                               'r_solvent_pm', 'chi_solvent', 'valence_solvent', 'structure_solvent', 
                               'r_solute_pm', 'chi_solute', 'valence_solute', 'structure_solute', ]
REGRESSION_FEATURES = ['r_diff', 'G_solvent_GPa', 'solute_at_pct']
REGRESSION_FEATURES_NONL = ['size_misfit', 'G_solvent_GPa', 'sqrt_concentration']
REGRESSION_FEATURES_ = ['physical_strengthening']

features = engineer_features(p_samples.data)
CLASSIFICATION = features
REGRESSION = features[features['solid_solution'] == 1].copy() 

Classifier = Modelling(CLASSIFICATION, 'solid_solution', CLASSIFICATION_FEATURES, 'classification')
Classifier.compare_model_types()
Classifier.evaluate_model_type()
Regressor = Modelling(REGRESSION, 'strength_increase_MPa', REGRESSION_FEATURES_, 'regression')
Regressor.compare_model_types()
Regressor.evaluate_model_type()

inputs = engineer_features(p_cand.data)

predicted_classifications = p_cand.data.copy()
predicted_classifications['solid_solution'] = Classifier.predict(inputs[CLASSIFICATION_FEATURES])
predicted_classifications['solid_solution_probability'] = (Classifier.best_model.predict_proba(inputs[CLASSIFICATION_FEATURES])[:, 1])

predicted_strength_increases = predicted_classifications[predicted_classifications['solid_solution'] == 1].copy()
predicted_strength_increases['strength_increase_MPa'] = Regressor.predict(inputs.loc[predicted_strength_increases.index, REGRESSION_FEATURES_])
predicted_strength_increases['performance_score'] = (predicted_strength_increases['strength_increase_MPa']*predicted_strength_increases['solid_solution_probability'])/predicted_strength_increases['density_solvent_g_cm3']

recommendations = predicted_strength_increases[['candidate_id', 'solvent', 'solute', 'strength_increase_MPa', 'density_solvent_g_cm3', 'performance_score']].sort_values(by='performance_score', ascending=False).head(3)
predicted_classifications.head(3)
predicted_strength_increases
recommendations