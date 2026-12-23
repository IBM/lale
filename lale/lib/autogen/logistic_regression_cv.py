import typing

from numpy import inf, nan
from packaging import version
from sklearn.linear_model import LogisticRegressionCV as Op

import lale.operators
from lale.docstrings import set_docstrings
from lale.operators import make_operator
from lale.schemas import Enum


class _LogisticRegressionCVImpl:
    def __init__(self, **hyperparams):
        self._hyperparams = hyperparams
        self._wrapped_model = Op(**self._hyperparams)

    def fit(self, X, y=None):
        if y is not None:
            self._wrapped_model.fit(X, y)
        else:
            self._wrapped_model.fit(X)
        return self

    def predict(self, X):
        return self._wrapped_model.predict(X)

    def predict_proba(self, X):
        return self._wrapped_model.predict_proba(X)

    def decision_function(self, X):
        return self._wrapped_model.decision_function(X)


_hyperparams_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "inherited docstring for LogisticRegressionCV    Logistic Regression CV (aka logit, MaxEnt) classifier.",
    "allOf": [
        {
            "type": "object",
            "required": [
                "Cs",
                "fit_intercept",
                "cv",
                "dual",
                "penalty",
                "scoring",
                "solver",
                "tol",
                "max_iter",
                "class_weight",
                "n_jobs",
                "verbose",
                "refit",
                "intercept_scaling",
                "multi_class",
                "random_state",
            ],
            "relevantToOptimizer": [
                "Cs",
                "fit_intercept",
                "cv",
                "dual",
                "penalty",
                "scoring",
                "solver",
                "tol",
                "max_iter",
                "multi_class",
            ],
            "additionalProperties": False,
            "properties": {
                "Cs": {
                    "XXX TODO XXX": "list of floats | int",
                    "description": "Each of the values in Cs describes the inverse of regularization strength",
                    "type": "integer",
                    "minimumForOptimizer": 10,
                    "maximumForOptimizer": 11,
                    "distribution": "uniform",
                    "default": 10,
                },
                "fit_intercept": {
                    "type": "boolean",
                    "default": True,
                    "description": "Specifies if a constant (a.k.a",
                },
                "cv": {
                    "description": """Cross-validation as integer or as object that has a split function.
                        The fit method performs cross validation on the input dataset for per
                        trial, and uses the mean cross validation performance for optimization.
                        This behavior is also impacted by handle_cv_failure flag.
                        If integer: number of folds in sklearn.model_selection.StratifiedKFold.
                        If object with split function: generator yielding (train, test) splits
                        as arrays of indices. Can use any of the iterators from
                        https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators.""",
                    "anyOf": [
                        {
                            "type": "integer",
                            "minimum": 1,
                            "default": 5,
                            "minimumForOptimizer": 3,
                            "maximumForOptimizer": 4,
                            "distribution": "uniform",
                        },
                        {"laleType": "Any", "forOptimizer": False},
                    ],
                },
                "dual": {
                    "type": "boolean",
                    "default": False,
                    "description": "Dual or primal formulation",
                },
                "penalty": {
                    "XXX TODO XXX": "str, 'l1' or 'l2'",
                    "description": "Used to specify the norm used in the penalization",
                    "enum": ["l1", "l2"],
                    "default": "l2",
                },
                "scoring": {
                    "anyOf": [
                        {"laleType": "callable", "forOptimizer": False},
                        {"enum": ["accuracy", None]},
                    ],
                    "default": None,
                    "description": "A string (see model evaluation documentation) or a scorer callable object / function with signature ``scorer(estimator, X, y)``",
                },
                "solver": {
                    "enum": ["newton-cg", "lbfgs", "liblinear", "sag", "saga"],
                    "default": "lbfgs",
                    "description": "Algorithm to use in the optimization problem",
                },
                "tol": {
                    "type": "number",
                    "minimumForOptimizer": 1e-08,
                    "maximumForOptimizer": 0.01,
                    "default": 0.0001,
                    "description": "Tolerance for stopping criteria.",
                },
                "max_iter": {
                    "type": "integer",
                    "minimumForOptimizer": 10,
                    "maximumForOptimizer": 1000,
                    "distribution": "uniform",
                    "default": 100,
                    "description": "Maximum number of iterations of the optimization algorithm.",
                },
                "class_weight": {
                    "XXX TODO XXX": "dict or 'balanced', optional",
                    "description": "Weights associated with classes in the form ``{class_label: weight}``",
                    "enum": ["balanced"],
                    "default": "balanced",
                },
                "n_jobs": {
                    "anyOf": [{"type": "integer"}, {"enum": [None]}],
                    "default": 1,
                    "description": "Number of CPU cores used during the cross-validation loop",
                },
                "verbose": {
                    "type": "integer",
                    "default": 0,
                    "description": "For the 'liblinear', 'sag' and 'lbfgs' solvers set verbose to any positive number for verbosity.",
                },
                "refit": {
                    "type": "boolean",
                    "default": True,
                    "description": "If set to True, the scores are averaged across all folds, and the coefs and the C that corresponds to the best score is taken, and a final refit is done using these parameters",
                },
                "intercept_scaling": {
                    "type": "number",
                    "default": 1.0,
                    "description": "Useful only when the solver 'liblinear' is used and self.fit_intercept is set to True",
                },
                "multi_class": {
                    "enum": ["ovr", "multinomial", "auto"],
                    "default": "ovr",
                    "description": "If the option chosen is 'ovr', then a binary problem is fit for each label",
                },
                "random_state": {
                    "anyOf": [
                        {"type": "integer"},
                        {"laleType": "numpy.random.RandomState"},
                        {"enum": [None]},
                    ],
                    "default": None,
                    "description": "If int, random_state is the seed used by the random number generator; If RandomState instance, random_state is the random number generator; If None, the random number generator is the RandomState instance used by `np.random`.",
                },
            },
        },
        {
            "XXX TODO XXX": "Parameter: dual > only implemented for l2 penalty with liblinear solver"
        },
        {"XXX TODO XXX": "Parameter: penalty > only l2 penalties"},
        {
            "XXX TODO XXX": "Parameter: solver > only 'newton-cg', 'sag', 'saga' and 'lbfgs' handle multinomial loss; 'liblinear' is limited to one-versus-rest schemes"
        },
        {
            "XXX TODO XXX": "Parameter: intercept_scaling > only when the solver 'liblinear' is used and self"
        },
    ],
}
_input_fit_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Fit the model according to the given training data.",
    "type": "object",
    "required": ["X", "y"],
    "properties": {
        "X": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "number"}},
            "description": "Training vector, where n_samples is the number of samples and n_features is the number of features.",
        },
        "y": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Target vector relative to X.",
        },
        "sample_weight": {
            "laleType": "Any",
            "XXX TODO XXX": "array-like, shape (n_samples,) optional",
            "description": "Array of weights that are assigned to individual samples",
        },
    },
}
_input_predict_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Predict class labels for samples in X.",
    "type": "object",
    "required": ["X"],
    "properties": {
        "X": {
            "anyOf": [
                {
                    "type": "array",
                    "items": {"laleType": "Any", "XXX TODO XXX": "item type"},
                    "XXX TODO XXX": "array_like or sparse matrix, shape (n_samples, n_features)",
                },
                {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
            ],
            "description": "Samples.",
        }
    },
}
_output_predict_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Predicted class label per sample.",
    "type": "array",
    "items": {"type": "number"},
}
_input_predict_proba_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Probability estimates.",
    "type": "object",
    "required": ["X"],
    "properties": {
        "X": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
    },
}
_output_predict_proba_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Returns the probability of the sample for each class in the model, where classes are ordered as they are in ``self.classes_``.",
    "type": "array",
    "items": {"type": "array", "items": {"type": "number"}},
}
_input_decision_function_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Predict confidence scores for samples.",
    "type": "object",
    "required": ["X"],
    "properties": {
        "X": {
            "anyOf": [
                {
                    "type": "array",
                    "items": {"laleType": "Any", "XXX TODO XXX": "item type"},
                    "XXX TODO XXX": "array_like or sparse matrix, shape (n_samples, n_features)",
                },
                {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                },
            ],
            "description": "Samples.",
        }
    },
}
_output_decision_function_schema = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Confidence scores per (sample, class) combination",
    "laleType": "Any",
    "XXX TODO XXX": "array, shape=(n_samples,) if n_classes == 2 else (n_samples, n_classes)",
}
_combined_schemas = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": "Combined schema for expected data and hyperparameters.",
    "documentation_url": "https://scikit-learn.org/0.20/modules/generated/sklearn.linear_model.LogisticRegressionCV#sklearn-linear_model-logisticregressioncv",
    "import_from": "sklearn.linear_model",
    "type": "object",
    "tags": {"pre": [], "op": ["estimator"], "post": []},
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
LogisticRegressionCV = make_operator(_LogisticRegressionCVImpl, _combined_schemas)


# Building blocks for the constraints below.  `l1_ratios` is None (or the
# string "warn", sklearn's default in 1.8/1.9) when unset.
_no_ratios = {"enum": [None, "warn"]}
_zero_ratios = {"type": "array", "items": {"enum": [0.0]}}
_one_ratios = {"type": "array", "items": {"enum": [1.0]}}
_zero_or_one_ratios = {"type": "array", "items": {"enum": [0.0, 1.0]}}
_ratios_array = {
    "type": "array",
    "minItems": 1,
    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
}
_l2_only_solvers = ["newton-cg", "newton-cholesky", "sag", "lbfgs"]


def _obj(**properties):
    return {"type": "object", "properties": properties}


def _drop_placeholder_constraints(op):
    allofs = op._schemas["properties"]["hyperparams"]["allOf"]
    allofs[1:] = [c for c in allofs[1:] if "XXX TODO XXX" not in c]


def _relevant_to_optimizer(op, remove=(), add=()):
    hp = op._schemas["properties"]["hyperparams"]["allOf"][0]
    return [k for k in hp["relevantToOptimizer"] if k not in remove] + list(add)


_solver_desc = """Algorithm to use in the optimization problem.
- 'lbfgs', 'newton-cg', 'newton-cholesky' and 'sag' only support an l2 penalty.
- 'liblinear' supports l1 and l2 penalties, but only handles binary classification.
- 'saga' supports all penalties, including elasticnet."""

# Fixes to the (old) auto-generated schema, which apply to all versions
LogisticRegressionCV = typing.cast(
    lale.operators.PlannedIndividualOp,
    LogisticRegressionCV.customize_schema(
        Cs={
            "description": "Each of the values in Cs describes the inverse of regularization strength. If Cs is an int, a grid of Cs values is chosen in a logarithmic scale between 1e-4 and 1e4.",
            "anyOf": [
                {
                    "type": "integer",
                    "minimum": 1,
                    "minimumForOptimizer": 10,
                    "maximumForOptimizer": 11,
                    "distribution": "uniform",
                    "default": 10,
                },
                {
                    "type": "array",
                    "items": {"type": "number", "exclusiveMinimum": True, "minimum": 0},
                    "forOptimizer": False,
                },
            ],
            "default": 10,
        },
        penalty={
            "description": "Used to specify the norm used in the penalization",
            "enum": ["l1", "l2", "elasticnet"],
            "default": "l2",
        },
        scoring={
            "anyOf": [
                {"laleType": "callable", "forOptimizer": False},
                {"type": "string", "forOptimizer": False},
                {"enum": ["accuracy", None]},
            ],
            "default": None,
            "description": "A string (see model evaluation documentation) or a scorer callable object / function with signature ``scorer(estimator, X, y)``. None means accuracy.",
        },
        class_weight={
            "description": "Weights associated with classes in the form ``{class_label: weight}``. If not given, all classes are supposed to have weight one. The 'balanced' mode uses the values of y to automatically adjust weights inversely proportional to class frequencies.",
            "anyOf": [
                {"enum": ["balanced", None]},
                {"type": "object", "forOptimizer": False},
            ],
            "default": None,
        },
        n_jobs={
            "anyOf": [{"type": "integer"}, {"enum": [None]}],
            "default": None,
            "description": "Number of CPU cores used during the cross-validation loop. None means 1 unless in a joblib.parallel_backend context. -1 means using all processors.",
        },
        l1_ratios={
            "description": "Floats between 0 and 1 passed as Elastic-Net mixing parameter (scaling between L1 and L2 penalties). All the values of the given array are tested by cross-validation and the one giving the best prediction score is used. Only used if penalty='elasticnet'.",
            "anyOf": [
                {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                {"enum": [None]},
            ],
            "default": None,
        },
        set_as_available=True,
    ),
)
_drop_placeholder_constraints(LogisticRegressionCV)

if lale.operators.sklearn_version >= version.Version("1.2"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            solver={
                "description": _solver_desc,
                "anyOf": [
                    {"enum": ["lbfgs", "newton-cg", "newton-cholesky", "sag", "saga"]},
                    # liblinear does not support multiclass classification since 1.8
                    {"enum": ["liblinear"], "forOptimizer": False},
                ],
                "default": "lbfgs",
            },
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version < version.Version("1.8"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            constraint=[
                {
                    "description": "The newton-cg, newton-cholesky, sag, and lbfgs solvers support only l2 penalties.",
                    "anyOf": [
                        _obj(solver={"not": {"enum": _l2_only_solvers}}),
                        _obj(penalty={"enum": ["l2"]}),
                    ],
                },
                {
                    "description": "The dual formulation is only implemented for l2 penalty with liblinear solver.",
                    "anyOf": [
                        _obj(dual={"enum": [False]}),
                        _obj(solver={"enum": ["liblinear"]}, penalty={"enum": ["l2"]}),
                    ],
                },
                {
                    "description": "Only 'saga' solver supports elasticnet penalty.",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(penalty={"enum": ["l1", "l2"]}),
                        _obj(solver={"enum": ["saga"]}),
                    ],
                },
                {
                    "description": "When penalty is elasticnet, l1_ratios must be specified and between 0 and 1.",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(penalty={"enum": ["l1", "l2"]}),
                        _obj(l1_ratios=_ratios_array),
                    ],
                },
            ],
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.8"):
    # https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegressionCV.html
    # `multi_class` was removed, `penalty` is deprecated in favor of `l1_ratios`,
    # and `use_legacy_attributes` was added.
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            multi_class=None,
            dual={
                "description": "Dual or primal formulation. Dual formulation is only implemented for l2 penalty with the liblinear solver. Prefer dual=False when n_samples > n_features. Only dual=False is searched, since the 'liblinear' solver is not searched (it does not support multiclass problems since 1.8).",
                "anyOf": [
                    {"enum": [False]},
                    {"enum": [True], "forOptimizer": False},
                ],
                "default": False,
            },
            relevantToOptimizer=_relevant_to_optimizer(
                LogisticRegressionCV, remove=["penalty", "multi_class"]
            ),
            penalty=Enum(
                values=["l1", "l2", "elasticnet", "deprecated"],
                desc="Deprecated since 1.8 (removed in 1.10), use `l1_ratios` instead: `l1_ratios=[0]` for 'l2', `l1_ratios=[1]` for 'l1', and floats between 0 and 1 for 'elasticnet'. Leave at 'deprecated' to use `l1_ratios`.",
                default="deprecated",
            ),
            l1_ratios={
                "description": "Floats between 0 and 1 passed as Elastic-Net mixing parameter (scaling between L1 and L2 penalties). For l1_ratio = 0 the penalty is an L2 penalty, for l1_ratio = 1 it is an L1 penalty, and for 0 < l1_ratio < 1 it is a combination of L1 and L2. All the values of the given array are tested by cross-validation and the one giving the best prediction score is used. None (and the default 'warn') are deprecated since 1.8 (an array will be required in 1.10; the default will change to [0.0]).",
                "anyOf": [
                    {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                    {"enum": [None, "warn"]},
                ],
                "default": "warn",
            },
            use_legacy_attributes={
                "anyOf": [{"type": "boolean"}, {"enum": ["warn"]}],
                "default": "warn",
                "description": "If True, use legacy values for attributes (e.g. `C_` is an ndarray of shape (n_classes,) with the same value repeated). If False, use the new, simplified attributes. The default will change from True to False in 1.10.",
            },
            set_as_available=True,
        ),
    )

if version.Version("1.8") <= lale.operators.sklearn_version < version.Version("1.10"):
    # An explicit `penalty` takes precedence; otherwise the penalty is implied by
    # `l1_ratios` (all 0 or unset: l2, all 1: l1, otherwise elasticnet).
    _implied_l2 = _obj(
        penalty={"enum": ["deprecated"]},
        l1_ratios={"anyOf": [_no_ratios, _zero_ratios]},
    )
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            constraint=[
                {
                    "description": "The newton-cg, newton-cholesky, sag, and lbfgs solvers support only l2 penalties (l1_ratios all 0).",
                    "anyOf": [
                        _obj(solver={"not": {"enum": _l2_only_solvers}}),
                        _obj(penalty={"enum": ["l2"]}),
                        _implied_l2,
                    ],
                },
                {
                    "description": "The dual formulation is only implemented for l2 penalty with liblinear solver.",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(dual={"enum": [False]}),
                        _obj(solver={"enum": ["liblinear"]}, penalty={"enum": ["l2"]}),
                        {
                            **_implied_l2,
                            "properties": {
                                **_implied_l2["properties"],
                                "solver": {"enum": ["liblinear"]},
                            },
                        },
                    ],
                },
                {
                    "description": "Only 'saga' solver supports elasticnet penalty (including l1_ratios other than all 0 or all 1 when penalty is not specified).",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(solver={"enum": ["saga"]}),
                        _obj(penalty={"enum": ["l1", "l2"]}),
                        _obj(
                            penalty={"enum": ["deprecated"]},
                            l1_ratios={
                                "anyOf": [_no_ratios, _zero_ratios, _one_ratios]
                            },
                        ),
                    ],
                },
                {
                    "description": "When penalty is elasticnet, l1_ratios must be specified and between 0 and 1.",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(penalty={"enum": ["l1", "l2", "deprecated"]}),
                        _obj(l1_ratios=_ratios_array),
                    ],
                },
            ],
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.10"):
    # https://scikit-learn.org/1.10/modules/generated/sklearn.linear_model.LogisticRegressionCV.html
    # `penalty` was removed, `alphas` replaces `Cs`, `l1_ratios` is now always
    # an array, and `dual`, `intercept_scaling` and the 'liblinear' solver are deprecated.
    _hp_schema = LogisticRegressionCV._schemas["properties"]["hyperparams"]["allOf"][0]
    _deprecated = {"enum": ["deprecated"]}
    _cs_schema = _hp_schema["properties"]["Cs"]
    _intercept_scaling_schema = _hp_schema["properties"]["intercept_scaling"]
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            relevantToOptimizer=_relevant_to_optimizer(
                LogisticRegressionCV, remove=["Cs", "dual"], add=["alphas"]
            ),
            penalty=None,
            alphas={
                **_cs_schema,
                "description": "Regularization strengths that multiply the penalty term (alpha = 1/C). If an int, a grid of alpha values is chosen on a logarithmic scale between 1e4 and 1e-4. Only one of `alphas` and the deprecated `Cs` may be set.",
            },
            Cs={
                "description": "Inverse regularization strengths; deprecated since 1.10 (removed in 1.14), use `alphas` instead (`alphas=Cs` for integers and `alphas=1/Cs` for array-likes).",
                "anyOf": [{"enum": ["deprecated"]}, *_cs_schema["anyOf"]],
                "default": "deprecated",
            },
            l1_ratios={
                "description": "Floats between 0 and 1 passed as Elastic-Net mixing parameter (scaling between L1 and L2 penalties). For l1_ratio = 0 the penalty is an L2 penalty, for l1_ratio = 1 it is an L1 penalty, and for 0 < l1_ratio < 1 it is a combination of L1 and L2. All the values of the given array are tested by cross-validation and the one giving the best prediction score is used.",
                "type": "array",
                "minItems": 1,
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "default": [0.0],
            },
            dual={
                "description": "Deprecated since 1.10 (removed in 1.12). Dual formulation is only implemented for l2 penalty with liblinear solver.",
                "anyOf": [{"type": "boolean"}, _deprecated],
                "default": "deprecated",
            },
            intercept_scaling={
                "description": "Deprecated since 1.10 (removed in 1.12). "
                + _intercept_scaling_schema.get("description", ""),
                "anyOf": [_intercept_scaling_schema, _deprecated],
                "default": "deprecated",
            },
            scoring={
                "anyOf": [
                    {"laleType": "callable", "forOptimizer": False},
                    {"type": "string", "forOptimizer": False},
                    {"enum": ["accuracy", None, "warn"]},
                ],
                "default": "warn",
                "description": "A string (see model evaluation documentation) or a scorer callable object / function with signature ``scorer(estimator, X, y)``. None means accuracy, which is deprecated: the default will change to 'neg_log_loss' in 1.11.",
            },
            solver={
                "description": """Algorithm to use in the optimization problem.
- 'auto' selects 'lbfgs' for max(l1_ratios) == 0, 'newton-cd-gram' for max(l1_ratios) > 0 and n_samples >= n_features, and 'newton-cd' otherwise.
- 'lbfgs', 'newton-cg', 'newton-cholesky' and 'sag' only support a pure L2 penalty (all l1_ratios 0).
- 'newton-cd', 'newton-cd-gram' and 'saga' support any l1_ratios in [0, 1].
- 'liblinear' (deprecated since 1.10, removed in 1.12) supports l1_ratios of 0 or 1, but only handles binary classification.""",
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
            use_legacy_attributes={
                "anyOf": [{"type": "boolean"}, {"enum": ["warn", "deprecated"]}],
                "default": "deprecated",
                "description": "If True, use legacy values for attributes. If False, use the new, simplified attributes. Deprecated since 1.10 (removed in 1.12), the default is now False.",
            },
            constraint=[
                {
                    "description": "Solvers other than auto, liblinear, newton-cd, newton-cd-gram, and saga support only a pure L2 penalty (all l1_ratios 0).",
                    "anyOf": [
                        _obj(l1_ratios=_zero_ratios),
                        _obj(
                            solver={
                                "enum": [
                                    "auto",
                                    "liblinear",
                                    "newton-cd",
                                    "newton-cd-gram",
                                    "saga",
                                ]
                            }
                        ),
                    ],
                },
                {
                    "description": "An elastic-net penalty (0 < l1_ratio < 1) is only supported by the auto, newton-cd, newton-cd-gram, and saga solvers.",
                    "anyOf": [
                        _obj(l1_ratios=_zero_or_one_ratios),
                        _obj(
                            solver={
                                "enum": ["auto", "newton-cd", "newton-cd-gram", "saga"]
                            }
                        ),
                    ],
                },
                {
                    "description": "Only one of alphas and the deprecated Cs may be set.",
                    "anyOf": [
                        _obj(Cs={"enum": ["deprecated"]}),
                        _obj(alphas={"enum": [10]}),
                    ],
                },
                {
                    "description": "The dual formulation is only implemented for l2 penalty (l1_ratios all 0) with the liblinear solver.",
                    "forOptimizer": False,
                    "anyOf": [
                        _obj(dual={"enum": [False, "deprecated"]}),
                        _obj(solver={"enum": ["liblinear"]}, l1_ratios=_zero_ratios),
                    ],
                },
            ],
            set_as_available=True,
        ),
    )
    del _hp_schema, _deprecated, _cs_schema, _intercept_scaling_schema

if lale.operators.sklearn_version >= version.Version("1.12"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            use_legacy_attributes=None,
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.8"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            solver={
                "anyOf": [
                    {
                        "enum": [
                            "lbfgs",
                            "newton-cg",
                            "sag",
                            "saga",
                        ],
                    },
                    {
                        "enum": ["liblinear"],
                        "forOptimizer": False,
                        "description": "liblinear is limited to binary classification since 1.8",
                    },
                ],
                "description": "Algorithm to use in the optimization problem.",
                "default": "lbfgs",
            },
            dual={
                "anyOf": [
                    {"enum": [False]},
                    {"enum": [True], "forOptimizer": False},
                ],
                "description": "Dual or primal formulation.",
                "default": False,
            },
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.9"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            scoring={
                "anyOf": [
                    {"laleType": "callable", "forOptimizer": False},
                    {"type": "string", "forOptimizer": False},
                    {"enum": [None, "warn"]},
                ],
                "default": "warn",
                "description": "A string or a scorer callable object / function. In 1.9, default is 'warn' and will change to 'neg_log_loss' in 1.11.",
            },
            set_as_available=True,
        ),
    )

if lale.operators.sklearn_version >= version.Version("1.11"):
    LogisticRegressionCV = typing.cast(
        lale.operators.PlannedIndividualOp,
        LogisticRegressionCV.customize_schema(
            scoring={
                "anyOf": [
                    {"laleType": "callable", "forOptimizer": False},
                    {"type": "string", "forOptimizer": False},
                    {"enum": [None]},
                ],
                "default": "neg_log_loss",
                "description": "A string or a scorer callable object / function. Default is 'neg_log_loss'.",
            },
            set_as_available=True,
        ),
    )

set_docstrings(LogisticRegressionCV)
