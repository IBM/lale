# Copyright 2019-2023 IBM Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import typing

import sklearn
import sklearn.linear_model
from packaging import version

import lale.docstrings
import lale.operators
from lale.schemas import AnyOf, Enum, Float, Null

logger = logging.getLogger(__name__)


_input_fit_schema = {
    "type": "object",
    "required": ["X", "y"],
    "additionalProperties": False,
    "properties": {
        "X": {
            "description": "Features; the outer array is over samples.",
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
        },
        "y": {
            "description": "Target class labels; the array is over samples.",
            "anyOf": [
                {"type": "array", "items": {"type": "number"}},
                {"type": "array", "items": {"type": "string"}},
                {"type": "array", "items": {"type": "boolean"}},
            ],
        },
    },
}

_input_predict_schema = {
    "type": "object",
    "required": ["X"],
    "additionalProperties": False,
    "properties": {
        "X": {
            "description": "Features; the outer array is over samples.",
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
        }
    },
}

_output_predict_schema = {
    "description": "Predicted class label per sample.",
    "anyOf": [
        {"type": "array", "items": {"type": "number"}},
        {"type": "array", "items": {"type": "string"}},
        {"type": "array", "items": {"type": "boolean"}},
    ],
}

_input_predict_proba_schema = {
    "type": "object",
    "required": ["X"],
    "additionalProperties": False,
    "properties": {
        "X": {
            "description": "Features; the outer array is over samples.",
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
        }
    },
}

_output_predict_proba_schema = {
    "description": "Probability of the sample for each class in the model.",
    "type": "array",
    "items": {"type": "array", "items": {"type": "number"}},
}

_input_decision_function_schema = {
    "type": "object",
    "required": ["X"],
    "additionalProperties": False,
    "properties": {
        "X": {
            "description": "Features; the outer array is over samples.",
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
        }
    },
}

_output_decision_function_schema = {
    "description": "Confidence scores for samples for each class in the model.",
    "anyOf": [
        {
            "description": "In the multi-way case, score per (sample, class) combination.",
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
        },
        {
            "description": "In the binary case, score for `self._classes[1]`.",
            "type": "array",
            "items": {"type": "number"},
        },
    ],
}

_hyperparams_schema = {
    "description": "Hyperparameter schema.",
    "allOf": [
        {
            "description": "This first sub-object lists all constructor arguments with their "
            "types, one at a time, omitting cross-argument constraints.",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "penalty",
                "dual",
                "tol",
                "C",
                "fit_intercept",
                "intercept_scaling",
                "class_weight",
                "random_state",
                "solver",
                "max_iter",
                "multi_class",
                "verbose",
                "warm_start",
                "n_jobs",
            ],
            "relevantToOptimizer": [
                "dual",
                "tol",
                "fit_intercept",
                "solver",
                "multi_class",
                "intercept_scaling",
                "max_iter",
            ],
            "properties": {
                "solver": {
                    "description": """Algorithm for optimization problem.
- For small datasets, 'liblinear' is a good choice, whereas 'sag' and
  'saga' are faster for large ones.
- For multiclass problems, only 'newton-cg', 'sag', 'saga' and 'lbfgs'
  handle multinomial loss; 'liblinear' is limited to one-versus-rest
  schemes.
- 'newton-cg', 'lbfgs', 'sag' and 'saga' handle L2 or no penalty
- 'liblinear' and 'saga' also handle L1 penalty
- 'saga' also supports 'elasticnet' penalty
- 'liblinear' does not support setting penalty='none'
Note that 'sag' and 'saga' fast convergence is only guaranteed on
features with approximately the same scale. You can
preprocess the data with a scaler from sklearn.preprocessing.""",
                    "enum": ["newton-cg", "lbfgs", "liblinear", "sag", "saga"],
                    "default": "liblinear",
                },
                "penalty": {
                    "description": "Norm used in the penalization.",
                    "enum": ["l1", "l2"],
                    "default": "l2",
                },
                "dual": {
                    "description": "Dual or primal formulation. Prefer dual=False when n_samples > n_features.",
                    "type": "boolean",
                    "default": False,
                },
                "C": {
                    "description": "Inverse regularization strength. Smaller values specify stronger regularization.",
                    "type": "number",
                    "distribution": "loguniform",
                    "minimum": 0.0,
                    "exclusiveMinimum": True,
                    "default": 1.0,
                    "minimumForOptimizer": 0.03125,
                    "maximumForOptimizer": 32768,
                },
                "tol": {
                    "description": "Tolerance for stopping criteria.",
                    "type": "number",
                    "minimum": 0.0,
                    "exclusiveMinimum": True,
                    "default": 0.0001,
                    "minimumForOptimizer": 1e-08,
                    "maximumForOptimizer": 0.01,
                },
                "fit_intercept": {
                    "description": "Specifies whether a constant (bias or intercept) should be added to the decision function.",
                    "type": "boolean",
                    "default": True,
                },
                "intercept_scaling": {
                    "description": """Useful only when the solver 'liblinear' is used
and self.fit_intercept is set to True. In this case, X becomes
[X, self.intercept_scaling],
i.e. a "synthetic" feature with constant value equal to
intercept_scaling is appended to the instance vector.
The intercept becomes "intercept_scaling * synthetic_feature_weight".
Note! the synthetic feature weight is subject to l1/l2 regularization
as all other features.
To lessen the effect of regularization on synthetic feature weight
(and therefore on the intercept) intercept_scaling has to be increased.""",
                    "type": "number",
                    "distribution": "uniform",
                    "minimum": 0.0,
                    "exclusiveMinimum": True,
                    "minimumForOptimizer": 0.0,
                    "maximumForOptimizer": 1.0,
                    "default": 1.0,
                },
                "class_weight": {
                    "anyOf": [
                        {
                            "description": "By default, all classes have weight 1.",
                            "enum": [None],
                        },
                        {
                            "description": """Uses the values of y to automatically adjust weights inversely
proportional to class frequencies in the input data as "n_samples / (n_classes * np.bincount(y))".""",
                            "enum": ["balanced"],
                        },
                        {
                            "description": 'Weights associated with classes in the form "{class_label: weight}".',
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                            "forOptimizer": False,
                        },
                    ],
                    "default": None,
                },
                "random_state": {
                    "description": "Seed of pseudo-random number generator for shuffling data when solver == ‘sag’, ‘saga’ or ‘liblinear’.",
                    "anyOf": [
                        {
                            "description": "RandomState used by np.random",
                            "enum": [None],
                        },
                        {
                            "description": "Use the provided random state, only affecting other users of that same random state instance.",
                            "laleType": "numpy.random.RandomState",
                        },
                        {"description": "Explicit seed.", "type": "integer"},
                    ],
                    "default": None,
                },
                "max_iter": {
                    "description": "Maximum number of iterations for solvers to converge.",
                    "type": "integer",
                    "distribution": "uniform",
                    "minimum": 1,
                    "minimumForOptimizer": 10,
                    "maximumForOptimizer": 1000,
                    "default": 100,
                },
                "multi_class": {
                    "description": """Approach for handling a multi-class problem.
If the option chosen is 'ovr', then a binary problem is fit for each
label. For 'multinomial' the loss minimised is the multinomial loss fit
across the entire probability distribution, *even when the data is
binary*. 'multinomial' is unavailable when solver='liblinear'.
'auto' selects 'ovr' if the data is binary, or if solver='liblinear',
and otherwise selects 'multinomial'.""",
                    "enum": ["ovr", "multinomial", "auto"],
                    "default": "ovr",
                },
                "verbose": {
                    "description": "For the liblinear and lbfgs solvers set verbose to any positive "
                    "number for verbosity.",
                    "type": "integer",
                    "default": 0,
                },
                "warm_start": {
                    "description": """When set to True, reuse the solution of the previous call to fit as initialization, otherwise, just erase the previous solution.
Useless for liblinear solver.""",
                    "type": "boolean",
                    "default": False,
                },
                "n_jobs": {
                    "description": """Number of CPU cores when parallelizing over classes if
multi_class is ovr.  This parameter is ignored when the "solver" is
set to 'liblinear' regardless of whether 'multi_class' is specified or
not.""",
                    "anyOf": [
                        {
                            "description": "1 unless in joblib.parallel_backend context.",
                            "enum": [None],
                        },
                        {"description": "Use all processors.", "enum": [-1]},
                        {
                            "description": "Number of CPU cores.",
                            "type": "integer",
                            "minimum": 1,
                        },
                    ],
                    "default": None,
                },
            },
        },
        {
            "description": "The newton-cg, sag, and lbfgs solvers support only l2 or no penalties.",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "solver": {
                            "not": {
                                "enum": ["newton-cg", "newton-cholesky", "sag", "lbfgs"]
                            }
                        }
                    },
                },
                {
                    "type": "object",
                    "properties": {"penalty": {"enum": ["l2", "none", None]}},
                },
            ],
        },
        {
            "description": "The dual formulation is only implemented for l2 "
            "penalty with the liblinear solver.",
            "anyOf": [
                {"type": "object", "properties": {"dual": {"enum": [False]}}},
                {
                    "type": "object",
                    "properties": {
                        "penalty": {"enum": ["l2"]},
                        "solver": {"enum": ["liblinear"]},
                    },
                },
            ],
        },
        {
            "description": "The multi_class multinomial option is unavailable when the solver is liblinear or newton-cholesky.",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"multi_class": {"not": {"enum": ["multinomial"]}}},
                },
                {
                    "type": "object",
                    "properties": {
                        "solver": {"not": {"enum": ["liblinear", "newton-cholesky"]}}
                    },
                },
            ],
        },
        {
            "description": "penalty='none' is not supported for the liblinear solver",
            "forOptimizer": False,
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"solver": {"not": {"enum": ["liblinear"]}}},
                },
                {
                    "type": "object",
                    "properties": {"penalty": {"not": {"enum": ["none", None]}}},
                },
            ],
        },
        {
            "description": "When penalty is elasticnet, l1_ratio must be between 0 and 1.",
            "forOptimizer": False,
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"penalty": {"not": {"enum": ["elasticnet"]}}},
                },
                {
                    "type": "object",
                    "properties": {
                        "l1_ratio": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        }
                    },
                },
            ],
        },
        {
            "description": "Only 'saga' solver supports elasticnet penalty",
            "forOptimizer": False,
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"penalty": {"not": {"enum": ["elasticnet"]}}},
                },
                {"type": "object", "properties": {"solver": {"enum": ["saga"]}}},
            ],
        },
    ],
}

_combined_schemas = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": """`Logistic regression`_ linear model from scikit-learn for classification.

.. _`Logistic regression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
""",
    "documentation_url": "https://lale.readthedocs.io/en/latest/modules/lale.lib.sklearn.logistic_regression.html",
    "import_from": "sklearn.linear_model",
    "type": "object",
    "tags": {
        "pre": ["~categoricals"],
        "op": ["estimator", "classifier", "interpretable", "has_partial_transform"],
        "post": ["probabilities"],
    },
    "properties": {
        "hyperparams": _hyperparams_schema,
        "input_fit": _input_fit_schema,
        "input_predict": _input_predict_schema,
        "output_predict": _output_predict_schema,
        "input_predict_proba": _input_predict_proba_schema,
        "output_predict_proba": _output_predict_proba_schema,
        "input_decision_function": _input_decision_function_schema,
        "output_decision_function": _output_decision_function_schema,
    },
}


class _LogisticRegressionImpl:
    def __init__(self, **hyperparams):
        self._wrapped_model = sklearn.linear_model.LogisticRegression(**hyperparams)

    def fit(self, X, y, **fit_params):
        try:
            self._wrapped_model.fit(X, y, **fit_params)
        except AttributeError as e:  # incompatibility old sklearn vs. new scipy
            import scipy

            message = f'Caught AttributeError("{str(e)}") during LogisticRegression.fit(..) call, scipy version {scipy.__version__}, sklearn version {lale.operators.sklearn_version}, solver {self._wrapped_model.solver}, max_iter {self._wrapped_model.max_iter}. Retrying with solver "saga".'
            logger.warning(message)
            old_solver = self._wrapped_model.solver
            self._wrapped_model.solver = "saga"
            self._wrapped_model.fit(X, y, **fit_params)
            self._wrapped_model.solver = old_solver
        return self

    def predict(self, X):
        return self._wrapped_model.predict(X)

    def predict_proba(self, X):
        return self._wrapped_model.predict_proba(X)

    def predict_log_proba(self, X):
        return self._wrapped_model.predict_log_proba(X)

    def decision_function(self, X):
        return self._wrapped_model.decision_function(X)

    def score(self, X, y, sample_weight=None):
        return self._wrapped_model.score(X, y, sample_weight=sample_weight)


LogisticRegression = lale.operators.make_operator(
    _LogisticRegressionImpl, _combined_schemas
)


if lale.operators.sklearn_version >= version.Version("0.21"):
    # old: https://scikit-learn.org/0.20/modules/generated/sklearn.linear_model.LogisticRegression.html
    # new: https://scikit-learn.org/0.21/modules/generated/sklearn.linear_model.LogisticRegression.html
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            penalty=Enum(
                values=["l1", "l2", "elasticnet", "none"],
                desc="Norm used in the penalization.",
                default="l2",
            ),
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("0.22"):
    # old: https://scikit-learn.org/0.21/modules/generated/sklearn.linear_model.LogisticRegression.html
    # new: https://scikit-learn.org/0.23/modules/generated/sklearn.linear_model.LogisticRegression.html
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            solver=Enum(
                values=["newton-cg", "lbfgs", "liblinear", "sag", "saga"],
                desc="Algorithm for optimization problem.",
                default="lbfgs",
            ),
            multi_class=Enum(
                values=["auto", "ovr", "multinomial"],
                desc="If the option chosen is `ovr`, then a binary problem is fit for each label. For `multinomial` the loss minimised is the multinomial loss fit across the entire probability distribution, even when the data is binary. `multinomial` is unavailable when solver=`liblinear`. `auto` selects `ovr` if the data is binary, or if solver=`liblinear`, and otherwise selects `multinomial`.",
                default="auto",
            ),
            l1_ratio=AnyOf(
                types=[Float(minimum=0.0, maximum=1.0), Null()],
                desc="The Elastic-Net mixing parameter.",
                default=None,
            ),
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.2"):
    # old: https://scikit-learn.org/1.1/modules/generated/sklearn.linear_model.LogisticRegression.html
    # new: https://scikit-learn.org/1.2/modules/generated/sklearn.linear_model.LogisticRegression.html
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            solver=Enum(
                values=[
                    "lbfgs",
                    "liblinear",
                    "newton-cg",
                    "newton-cholesky",
                    "sag",
                    "saga",
                ],
                desc="""Algorithm to use in the optimization problem. Default is ‘lbfgs’. To choose a solver, you might want to consider the following aspects:
For small datasets, ‘liblinear’ is a good choice, whereas ‘sag’ and ‘saga’ are faster for large ones;
For multiclass problems, only ‘newton-cg’, ‘sag’, ‘saga’ and ‘lbfgs’ handle multinomial loss;
‘liblinear’ and is limited to one-versus-rest schemes.
‘newton-cholesky’ is a good choice for n_samples >> n_features, especially with one-hot encoded categorical features with rare categories. Note that it is limited to binary classification and the one-versus-rest reduction for multiclass classification. Be aware that the memory usage of this solver has a quadratic dependency on n_features because it explicitly computes the Hessian matrix.
""",
                default="lbfgs",
            ),
            penalty=AnyOf(
                [
                    Enum(values=["l1", "l2", "elasticnet", None]),
                    Enum(
                        values=["none"],
                        desc="deprecated.  Use None instead",
                        forOptimizer=False,
                    ),
                ],
                desc="Norm used in the penalization.",
                default="l2",
            ),
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.4"):
    # old: https://scikit-learn.org/1.1/modules/generated/sklearn.linear_model.LogisticRegression.html
    # new: https://scikit-learn.org/1.2/modules/generated/sklearn.linear_model.LogisticRegression.html
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            penalty=Enum(
                values=["l1", "l2", "elasticnet", None],
                desc="Norm used in the penalization.",
                default="l2",
            ),
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.5"):
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            multi_class={
                "anyOf": [
                    {"enum": ["ovr", "multinomial", "auto"]},
                    {"enum": ["deprecated"]},
                ],
                "default": "deprecated",
                "description": "the recommended ‘multinomial’ will always be used for n_classes >= 3. Solvers that do not support ‘multinomial’ will raise an error. Use sklearn.multiclass.OneVsRestClassifier(LogisticRegression()) if you still want to use OvR.",
            },
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.6"):
    old_constraint = {
        "description": "The multi_class multinomial option is unavailable when the solver is liblinear or newton-cholesky.",
        "anyOf": [
            {
                "type": "object",
                "properties": {"multi_class": {"not": {"enum": ["multinomial"]}}},
            },
            {
                "type": "object",
                "properties": {
                    "solver": {"not": {"enum": ["liblinear", "newton-cholesky"]}}
                },
            },
        ],
    }
    relaxed_constraint = {
        "description": "The multi_class multinomial option is unavailable when the solver is liblinear or newton-cholesky.",
        "anyOf": [
            {
                "type": "object",
                "properties": {"multi_class": {"not": {"enum": ["multinomial"]}}},
            },
            {
                "type": "object",
                "properties": {"solver": {"not": {"enum": ["liblinear"]}}},
            },
        ],
    }
    allofs: typing.List[typing.Any] = LogisticRegression._schemas["properties"][
        "hyperparams"
    ]["allOf"]
    for i, v in enumerate(allofs):
        if v == old_constraint:
            allofs[i] = relaxed_constraint
            break


def _drop_constraints(op, description_prefixes):
    """Remove (in place) the cross-argument constraints whose description starts
    with one of the given prefixes."""
    all_of = op._schemas["properties"]["hyperparams"]["allOf"]
    all_of[1:] = [
        c
        for c in all_of[1:]
        if not any(c.get("description", "").startswith(p) for p in description_prefixes)
    ]


if lale.operators.sklearn_version >= version.Version("1.8"):
    # https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html
    # `multi_class` was removed, `penalty` and `n_jobs` were deprecated in favor of
    # `l1_ratio`, which now has a default of 0.0 (pure L2 penalty).
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            multi_class=None,
            dual={
                "description": "Dual or primal formulation. Dual formulation is only implemented for l2 penalty with the liblinear solver. Prefer dual=False when n_samples > n_features. Only dual=False is searched, since the 'liblinear' solver is not searched (it does not support multiclass problems since 1.8).",
                "anyOf": [
                    {"enum": [False]},
                    {"enum": [True], "forOptimizer": False},
                ],
                "default": False,
            },
            penalty=Enum(
                values=["l1", "l2", "elasticnet", "deprecated", None],
                desc="Deprecated since 1.8 (removed in 1.10), use `l1_ratio` instead: `l1_ratio=0` for 'l2', `l1_ratio=1` for 'l1', and any float between 0 and 1 for 'elasticnet'. Leave at 'deprecated' to use `l1_ratio`.",
                default="deprecated",
            ),
            l1_ratio=AnyOf(
                types=[Float(minimum=0.0, maximum=1.0), Null()],
                desc="The Elastic-Net mixing parameter. `l1_ratio=1` gives a pure L1 penalty, `l1_ratio=0` a pure L2 penalty, and values in between an elastic-net penalty. None is deprecated since 1.8 and equivalent to 0.0.",
                default=0.0,
            ),
            solver={
                "description": """Algorithm to use in the optimization problem. Default is 'lbfgs'.
- 'lbfgs', 'newton-cg', 'newton-cholesky' and 'sag' only support a pure L2 penalty (l1_ratio=0).
- 'liblinear' supports l1_ratio=0 or l1_ratio=1, but only handles binary classification.
- 'saga' supports any l1_ratio in [0, 1].
- 'newton-cholesky' is a good choice for n_samples >> n_features * n_classes, especially with one-hot encoded categorical features with rare categories. Be aware that the memory usage of this solver has a quadratic dependency on n_features * n_classes because it explicitly computes the full Hessian matrix.
- 'sag' and 'saga' are faster for large datasets; their fast convergence is only guaranteed on features with approximately the same scale.""",
                "anyOf": [
                    {"enum": ["lbfgs", "newton-cg", "newton-cholesky", "sag", "saga"]},
                    # liblinear does not support multiclass classification since 1.8
                    {"enum": ["liblinear"], "forOptimizer": False},
                ],
                "default": "lbfgs",
            },
            n_jobs={
                "description": "Does not have any effect. Deprecated since 1.8 (removed in 1.10).",
                "anyOf": [
                    {"enum": [None]},
                    {"type": "integer"},
                ],
                "default": None,
            },
            set_as_available=True,
        ),
    )
    # The old constraints are expressed in terms of `multi_class` and `penalty`
    _drop_constraints(
        LogisticRegression,
        [
            "The newton-cg, sag, and lbfgs solvers support only l2",
            "The dual formulation is only implemented",
            "The multi_class multinomial option",
            "When penalty is elasticnet, l1_ratio must be",
            "Only 'saga' solver supports elasticnet penalty",
        ],
    )

if version.Version("1.8") <= lale.operators.sklearn_version < version.Version("1.10"):
    # An explicit `penalty` takes precedence; otherwise the penalty is
    # implied by `l1_ratio` (0: l2, 1: l1, in between: elasticnet).
    _l2_penalty = {"properties": {"penalty": {"enum": ["l2"]}}}
    _implied_l2_penalty = {
        "properties": {
            "penalty": {"enum": ["deprecated"]},
            "l1_ratio": {"enum": [0.0, None]},
        }
    }
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            constraint=[
                {
                    "description": "The newton-cg, newton-cholesky, sag, and lbfgs solvers support only l2 or no penalties (l2 corresponds to l1_ratio=0).",
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "solver": {
                                    "not": {
                                        "enum": [
                                            "newton-cg",
                                            "newton-cholesky",
                                            "sag",
                                            "lbfgs",
                                        ]
                                    }
                                }
                            },
                        },
                        {
                            "type": "object",
                            "properties": {"penalty": {"enum": ["l2", None]}},
                        },
                        {"type": "object", **_implied_l2_penalty},
                    ],
                },
                {
                    "description": "The dual formulation is only implemented for l2 penalty with the liblinear solver.",
                    "forOptimizer": False,
                    "anyOf": [
                        {"type": "object", "properties": {"dual": {"enum": [False]}}},
                        {
                            "type": "object",
                            "properties": {
                                "solver": {"enum": ["liblinear"]},
                                **_l2_penalty["properties"],
                            },
                        },
                        {
                            "type": "object",
                            "properties": {
                                "solver": {"enum": ["liblinear"]},
                                **_implied_l2_penalty["properties"],
                            },
                        },
                    ],
                },
                {
                    "description": "When penalty is elasticnet, l1_ratio must be specified and between 0 and 1.",
                    "forOptimizer": False,
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "penalty": {"not": {"enum": ["elasticnet"]}}
                            },
                        },
                        {
                            "type": "object",
                            "properties": {
                                "l1_ratio": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                }
                            },
                        },
                    ],
                },
                {
                    "description": "Only 'saga' solver supports elasticnet penalty (including 0 < l1_ratio < 1 when penalty is not specified).",
                    "forOptimizer": False,
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"solver": {"enum": ["saga"]}},
                        },
                        {
                            "type": "object",
                            "properties": {"penalty": {"enum": ["l1", "l2", None]}},
                        },
                        {
                            "type": "object",
                            "properties": {
                                "penalty": {"enum": ["deprecated"]},
                                "l1_ratio": {"enum": [0.0, 1.0, None]},
                            },
                        },
                    ],
                },
            ],
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.10"):
    # https://scikit-learn.org/1.10/modules/generated/sklearn.linear_model.LogisticRegression.html
    # `penalty` and `n_jobs` were removed, `alpha` replaces `C`, and the
    # `dual`, `intercept_scaling` parameters and the 'liblinear' solver are deprecated.
    _hp_schema = LogisticRegression._schemas["properties"]["hyperparams"]["allOf"][0]
    _deprecated = {"enum": ["deprecated"]}
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            relevantToOptimizer=[
                k
                for k in _hp_schema["relevantToOptimizer"]
                if k not in ("dual", "intercept_scaling")
            ],
            penalty=None,
            n_jobs=None,
            alpha={
                "description": "Regularization strength that multiplies the penalty term. `alpha=0` is equivalent to unpenalized logistic regression. The new `alpha` is equivalent to `C=1/alpha`. Only one of `alpha` and the deprecated `C` may be set.",
                "type": "number",
                "minimum": 0.0,
                "default": 1.0,
            },
            C={
                "description": "Inverse regularization strength; deprecated since 1.10 (removed in 1.14), use `alpha` instead.",
                "anyOf": [_hp_schema["properties"]["C"], _deprecated],
                "default": "deprecated",
            },
            l1_ratio=Float(
                minimum=0.0,
                maximum=1.0,
                desc="The Elastic-Net mixing parameter. `l1_ratio=1` gives a pure L1 penalty, `l1_ratio=0` a pure L2 penalty, and values in between an elastic-net penalty.",
                default=0.0,
            ),
            dual={
                "description": "Deprecated since 1.10 (removed in 1.12). Dual formulation is only implemented for l2 penalty with the liblinear solver.",
                "anyOf": [{"type": "boolean"}, _deprecated],
                "default": "deprecated",
            },
            intercept_scaling={
                "description": "Deprecated since 1.10 (removed in 1.12). "
                + _hp_schema["properties"]["intercept_scaling"]["description"],
                "anyOf": [_hp_schema["properties"]["intercept_scaling"], _deprecated],
                "default": "deprecated",
            },
            solver={
                "description": """Algorithm to use in the optimization problem.
- 'auto' selects a good default solver: 'lbfgs' for l1_ratio == 0, 'newton-cd-gram' for l1_ratio > 0 and n_samples >= n_features, and 'newton-cd' for l1_ratio > 0 and n_features > n_samples.
- 'lbfgs', 'newton-cg', 'newton-cholesky' and 'sag' only support a pure L2 penalty (l1_ratio=0).
- 'newton-cd', 'newton-cd-gram' and 'saga' support any l1_ratio in [0, 1].
- 'liblinear' (deprecated since 1.10, removed in 1.12) supports l1_ratio=0 or l1_ratio=1, but only handles binary classification.
- 'sag' and 'saga' fast convergence is only guaranteed on features with approximately the same scale.""",
                "anyOf": [
                    {
                        "enum": [
                            "auto",
                            "lbfgs",
                            "newton-cd",
                            "newton-cd-gram",
                            "newton-cg",
                            "newton-cholesky",
                            "sag",
                            "saga",
                        ]
                    },
                    # liblinear does not support multiclass classification
                    {"enum": ["liblinear"], "forOptimizer": False},
                ],
                "default": "auto",
            },
            set_as_available=True,
        ),
    )
    del _hp_schema, _deprecated
    # The old constraints are expressed in terms of `penalty`, which no longer exists
    _drop_constraints(
        LogisticRegression,
        [
            "The newton-cg, newton-cholesky, sag, and lbfgs solvers support only",
            "The dual formulation is only implemented",
            "penalty='none' is not supported",
            "When penalty is elasticnet",
            "Only 'saga' solver supports elasticnet",
        ],
    )
    LogisticRegression = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegression.customize_schema(
            constraint=[
                {
                    "description": "Solvers other than liblinear, newton-cd, newton-cd-gram, saga (and auto) support only a pure L2 penalty (l1_ratio=0).",
                    "anyOf": [
                        {"type": "object", "properties": {"l1_ratio": {"enum": [0.0]}}},
                        {
                            "type": "object",
                            "properties": {
                                "solver": {
                                    "anyOf": [
                                        {
                                            "enum": [
                                                "auto",
                                                "newton-cd",
                                                "newton-cd-gram",
                                                "saga",
                                            ]
                                        },
                                        {"enum": ["liblinear"], "forOptimizer": False},
                                    ]
                                }
                            },
                        },
                    ],
                },
                {
                    "description": "An elastic-net penalty (0 < l1_ratio < 1) is only supported by the auto, newton-cd, newton-cd-gram, and saga solvers.",
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"l1_ratio": {"enum": [0.0, 1.0]}},
                        },
                        {
                            "type": "object",
                            "properties": {
                                "solver": {
                                    "enum": [
                                        "auto",
                                        "newton-cd",
                                        "newton-cd-gram",
                                        "saga",
                                    ]
                                }
                            },
                        },
                    ],
                },
                {
                    "description": "Only one of alpha and the deprecated C may be set.",
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"C": {"enum": ["deprecated"]}},
                        },
                        {"type": "object", "properties": {"alpha": {"enum": [1.0]}}},
                    ],
                },
                {
                    "description": "The dual formulation is only implemented for l2 penalty (l1_ratio=0) with the liblinear solver.",
                    "forOptimizer": False,
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"dual": {"enum": [False, "deprecated"]}},
                        },
                        {
                            "type": "object",
                            "properties": {
                                "solver": {"enum": ["liblinear"]},
                                "l1_ratio": {"enum": [0.0]},
                            },
                        },
                    ],
                },
            ],
            set_as_available=True,
        ),
    )

lale.docstrings.set_docstrings(LogisticRegression)
