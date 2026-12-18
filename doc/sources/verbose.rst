.. Copyright 2020 Intel Corporation
..
.. Licensed under the Apache License, Version 2.0 (the "License");
.. you may not use this file except in compliance with the License.
.. You may obtain a copy of the License at
..
..     http://www.apache.org/licenses/LICENSE-2.0
..
.. Unless required by applicable law or agreed to in writing, software
.. distributed under the License is distributed on an "AS IS" BASIS,
.. WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
.. See the License for the specific language governing permissions and
.. limitations under the License.

.. _verbose:

############
Verbose Mode
############

Use |sklearnex| in verbose mode to find out which implementation of the algorithm is currently used,
|sklearnex| or original Scikit-learn.

.. note:: Verbose mode is only available for :ref:`supported algorithms <sklearn_algorithms>`.

To enable verbose mode, set the ``SKLEARNEX_VERBOSE`` environment variable as shown below:

- On Linux* OS ::

     export SKLEARNEX_VERBOSE=INFO

- On Windows* OS ::

     set SKLEARNEX_VERBOSE=INFO

Alternatively, get |sklearnex| logger and set its logging level in the Python code::

     import logging
     logger = logging.getLogger('sklearnex')
     logger.setLevel(logging.INFO)

At ``INFO`` level, the log shows which implementation ran for each supported call.
Use ``DEBUG`` to see the checks that triggered fallback.

For example, for DBSCAN you get one of these print statements depending on which implementation is used::

    INFO:sklearnex: sklearn.cluster.DBSCAN.fit: running accelerated version on CPU

::

    INFO:sklearnex: sklearn.cluster.DBSCAN.fit: fallback to original Scikit-learn

The :download:`verbose mode example <../../examples/sklearnex/verbose_mode.py>`
compares two :class:`sklearn.cluster.DBSCAN` configurations and reports their
clustering scores. The ``DEBUG`` log shows the failed algorithm and metric checks.

The :download:`classification pipeline example <../../examples/sklearnex/verify_acceleration.py>`
compares the scikit-learn and |sklearnex| random forests on the same train and test
split. The |sklearnex| pipeline trains with dense data and predicts on dense and
sparse representations of the same test data. Read the logs for the backend
used by each operation.
