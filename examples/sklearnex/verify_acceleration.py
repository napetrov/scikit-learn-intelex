# ==============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Compare backend selection for fit and predict in a classification pipeline."""

import logging

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from sklearnex.ensemble import RandomForestClassifier as AcceleratedRandomForestClassifier

logging.getLogger("sklearnex").setLevel(logging.INFO)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
# Add missing values to exercise the imputer in both pipelines.
X_train[::10, 0] = np.nan
X_test[::10, 0] = np.nan
X_test_sparse = csr_matrix(X_test)

for name, classifier in (
    ("scikit-learn", RandomForestClassifier),
    ("sklearnex", AcceleratedRandomForestClassifier),
):
    print(f"\n{name} pipeline", flush=True)
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        classifier(n_estimators=30, criterion="gini", random_state=42, n_jobs=1),
    )
    pipeline.fit(X_train, y_train)

    for representation, features in (("dense", X_test), ("sparse", X_test_sparse)):
        print(f"Predict on {representation} input", flush=True)
        predictions = pipeline.predict(features)
        print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.3f}")
