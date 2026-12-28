from lale.schema_ranges import SchemaRange


def test_exclusive_maximum_survives_an_optimizer_minimum():
    schema = {
        "minimum": 0,
        "maximum": 10,
        "exclusiveMaximum": True,
        "minimumForOptimizer": 2,
        "maximumForOptimizer": 10,
    }

    range_ = SchemaRange.fromSchemaForOptimizer(schema)

    assert range_.exclusive_maximum


def test_exclusive_minimum_survives_an_optimizer_maximum():
    schema = {
        "minimum": 0,
        "maximum": 10,
        "exclusiveMinimum": True,
        "minimumForOptimizer": 0,
        "maximumForOptimizer": 8,
    }

    range_ = SchemaRange.fromSchemaForOptimizer(schema)

    assert range_.exclusive_minimum


def test_diff_of_a_range_without_a_maximum():
    range_ = SchemaRange(minimum=1)
    excluded = SchemaRange(minimum=0, maximum=1, exclusive_minimum=True)

    assert range_.diff(excluded)

    assert range_.minimum == 1
    assert range_.exclusive_minimum
    assert range_.maximum is None
