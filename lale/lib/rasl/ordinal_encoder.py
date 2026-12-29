# Copyright 2021 IBM Corporation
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

import typing
from typing import Any, Tuple

import numpy as np

import lale.docstrings
import lale.helpers
import lale.operators
from lale.expressions import collect_set, isnull, it, ite, replace
from lale.lib.dataframe import count, get_columns
from lale.lib.sklearn import ordinal_encoder

from ._util import _is_missing_value, sorted_categories
from .aggregate import Aggregate
from .map import Map
from .monoid import Monoid, MonoidableOperator


class _OrdinalEncoderMonoid(Monoid):
    def __init__(self, *, n_samples_seen_, feature_names_in_, categories_):
        self.n_samples_seen_ = n_samples_seen_
        self.feature_names_in_ = feature_names_in_
        self.categories_ = categories_

    def combine(self, other: "_OrdinalEncoderMonoid"):
        n_samples_seen_ = self.n_samples_seen_ + other.n_samples_seen_
        assert list(self.feature_names_in_) == list(other.feature_names_in_)
        assert len(self.categories_) == len(other.categories_)
        combined_categories = [
            sorted_categories(list(self.categories_[i]) + list(other.categories_[i]))
            for i in range(len(self.categories_))
        ]
        return _OrdinalEncoderMonoid(
            n_samples_seen_=n_samples_seen_,
            feature_names_in_=self.feature_names_in_,
            categories_=combined_categories,
        )


class _OrdinalEncoderImpl(MonoidableOperator[_OrdinalEncoderMonoid]):
    def __init__(
        self,
        *,
        categories="auto",
        dtype="float64",
        handle_unknown="error",
        unknown_value=None,
    ):
        self._hyperparams = {
            "categories": categories,
            "dtype": dtype,
            "handle_unknown": handle_unknown,
            "unknown_value": unknown_value,
        }

    def transform(self, X):
        if self._transformer is None:
            self._transformer = self._build_transformer()
        return self._transformer.transform(X)

    @property
    def n_samples_seen_(self):
        return getattr(self._monoid, "n_samples_seen_", 0)

    @property
    def categories_(self):
        return getattr(self._monoid, "categories_", None)

    @property
    def feature_names_in_(self):
        return getattr(self._monoid, "feature_names_in_", None)

    def from_monoid(self, monoid: _OrdinalEncoderMonoid):
        self._monoid = monoid
        self.n_features_in_ = len(monoid.feature_names_in_)
        self._transformer = None

    def _build_transformer(self):
        assert self._monoid is not None

        from lale.helpers import safe_issubdtype

        def simplify_val(v):
            if safe_issubdtype(type(v), np.integer):
                return int(v)
            if safe_issubdtype(type(v), np.floating):
                return float(v)
            if isinstance(v, np.str_):
                return str(v)
            return v

        columns = {}
        for col_idx, col_name in enumerate(self._monoid.feature_names_in_):
            categories = self._monoid.categories_[col_idx]
            encoded = replace(
                it[col_name],
                {
                    simplify_val(cat_value): simplify_val(cat_idx)
                    for cat_idx, cat_value in enumerate(categories)
                    if not _is_missing_value(cat_value)
                },
                handle_unknown="use_encoded_value",
                unknown_value=self._hyperparams["unknown_value"],
            )
            if any(_is_missing_value(cat_value) for cat_value in categories):
                # scikit-learn encodes a missing value as nan, not as a category code.
                encoded = ite(isnull(it[col_name]), np.nan, encoded)
            columns[col_name] = encoded
        return Map(columns=columns)

    def to_monoid(self, batch: Tuple[Any, Any]):
        hyperparams = self._hyperparams
        X, _ = batch
        n_samples_seen_ = count(X)
        feature_names_in_ = get_columns(X)
        if hyperparams["categories"] == "auto":
            agg_op = Aggregate(
                columns={c: collect_set(it[c]) for c in feature_names_in_}
            )
            agg_data = agg_op.transform(X)
            if lale.helpers._is_spark_df(agg_data):
                agg_data = agg_data.toPandas()
            categories_ = [
                sorted_categories(agg_data.loc[0, c]) for c in feature_names_in_
            ]
        else:
            categories_ = hyperparams["categories"]
        return _OrdinalEncoderMonoid(
            n_samples_seen_=n_samples_seen_,
            feature_names_in_=feature_names_in_,
            categories_=categories_,
        )


_combined_schemas = {
    "$schema": "http://json-schema.org/draft-04/schema#",
    "description": """Relational algebra reimplementation of scikit-learn's `OrdinalEncoder`_ transformer that encodes categorical features as numbers.
Works on both pandas and Spark dataframes by using `Aggregate`_ for `fit` and `Map`_ for `transform`, which in turn use the appropriate backend.

.. _`OrdinalEncoder`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html
.. _`Aggregate`: https://lale.readthedocs.io/en/latest/modules/lale.lib.rasl.aggregate.html
.. _`Map`: https://lale.readthedocs.io/en/latest/modules/lale.lib.rasl.map.html
""",
    "documentation_url": "https://lale.readthedocs.io/en/latest/modules/lale.lib.rasl.ordinal_encoder.html",
    "type": "object",
    "tags": {
        "pre": ["categoricals"],
        "op": ["transformer", "interpretable"],
        "post": [],
    },
    "properties": {
        "hyperparams": ordinal_encoder._hyperparams_schema,
        "input_fit": ordinal_encoder._input_fit_schema,
        "input_transform": ordinal_encoder._input_transform_schema,
        "output_transform": ordinal_encoder._output_transform_schema,
    },
}

OrdinalEncoder = lale.operators.make_operator(_OrdinalEncoderImpl, _combined_schemas)

OrdinalEncoder = typing.cast(
    lale.operators.PlannedIndividualOp,
    OrdinalEncoder.customize_schema(
        encode_unknown_with=None,
        dtype={
            "enum": ["float64"],
            "description": "This implementation only supports `dtype='float64'`.",
            "default": "float64",
        },
        handle_unknown={
            "enum": ["use_encoded_value"],
            "description": "This implementation only supports `handle_unknown='use_encoded_value'`.",
            "default": "use_encoded_value",
        },
        unknown_value={
            "anyOf": [
                {"type": "integer"},
                {"enum": [np.nan, None]},
            ],
            "description": "The encoded value of unknown categories to use when `handle_unknown='use_encoded_value'`. It has to be distinct from the values used to encode any of the categories in fit. If set to np.nan, the dtype hyperparameter must be a float dtype.",
        },
    ),
)

lale.docstrings.set_docstrings(OrdinalEncoder)
