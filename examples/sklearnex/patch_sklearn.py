# ==============================================================================
# Copyright 2023 Intel Corporation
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

from sklearn.cluster import DBSCAN as OriginalDBSCAN
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from sklearnex import (
    get_patch_names,
    is_patched_instance,
    patch_sklearn,
    sklearn_is_patched,
    unpatch_sklearn,
)

name = "sklearn.cluster.DBSCAN"
assert name in get_patch_names()
patch_sklearn(name)

# An earlier import still refers to the original class.
from sklearn.cluster import DBSCAN

print(f"Current sklearn patch active: {sklearn_is_patched(name)}")
print(f"Earlier import uses sklearnex: {is_patched_instance(OriginalDBSCAN())}")
print(f"New import uses sklearnex: {is_patched_instance(DBSCAN())}")

centers = [[1, 1], [-1, -1], [1, -1]]
X, _ = make_blobs(n_samples=750, centers=centers, cluster_std=0.4, random_state=0)

X = StandardScaler().fit_transform(X)

db = DBSCAN(eps=0.3, min_samples=10).fit(X)
labels = db.labels_

# Number of clusters in labels, ignoring noise if present.
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
n_noise_ = list(labels).count(-1)

print("Estimated number of clusters: %d" % n_clusters_)
print("Estimated number of noise points: %d" % n_noise_)

unpatch_sklearn(name)
print(f"Current sklearn patch active after undo: {sklearn_is_patched(name)}")
print(f"Previously fitted estimator uses sklearnex: {is_patched_instance(db)}")
