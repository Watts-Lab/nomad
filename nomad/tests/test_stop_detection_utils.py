import pandas as pd
import numpy as np
import pytest
import nomad.stop_detection.utils as utils


@pytest.mark.parametrize('metric', ['euclidean', 'haversine'])
def test_medoid_matches_dense_distances_with_repeated_coordinates(metric):
    rng = np.random.default_rng(71)
    points = rng.normal(scale=0.01, size=(25, 2)) + [40., -73.]
    coords = np.repeat(points, rng.integers(1, 5, len(points)), axis=0)
    rng.shuffle(coords)
    distances = (utils._pairwise_haversine(np.radians(coords))
                 if metric == 'haversine' else utils.cdist(coords, coords))
    expected = coords[np.argmin(distances.sum(axis=1))]
    np.testing.assert_array_equal(utils._medoid(coords, metric), expected)


@pytest.mark.parametrize('metric', ['euclidean', 'haversine'])
def test_medoid_weights_repeated_coordinates(metric):
    # Counting [0, 2] once would make the middle point [0, 1] the medoid.
    coords = np.array([[0., 0.], [0., 1.], [0., 2.], [0., 2.], [0., 2.]])
    np.testing.assert_array_equal(utils._medoid(coords, metric), [0., 2.])
    np.testing.assert_array_equal(utils._medoid(np.repeat(coords[:1], 10, axis=0), metric), coords[0])


@pytest.mark.parametrize('metric', ['euclidean', 'haversine'])
def test_medoid_ties_return_first_occurrence(metric):
    tied = np.array([[0., 2.], [0., 0.], [0., 2.], [0., 0.]])
    np.testing.assert_array_equal(utils._medoid(tied, metric), tied[0])


@pytest.mark.parametrize('metric', ['euclidean', 'haversine'])
def test_medoid_limits_distance_allocation(metric, monkeypatch):
    coords = np.column_stack((np.linspace(40., 40.1, 1200), np.full(1200, -73.)))
    distance_function = 'haversine_distances' if metric == 'haversine' else 'cdist'
    original = getattr(utils, distance_function)
    shapes = []

    def bounded_distances(left, right, **kwargs):
        shapes.append((len(left), len(right)))
        assert len(left) * len(right) * 8 <= 8 * 1024 * 1024
        return original(left, right, **kwargs)

    monkeypatch.setattr(utils, distance_function, bounded_distances)
    medoid = utils._medoid(coords, metric)
    assert len(shapes) > 1
    assert sum(rows for rows, _ in shapes) == len(coords)
    assert any(np.array_equal(medoid, point) for point in coords)


def test_summarize_stops_coordinate_aggregation():
    data = pd.DataFrame({"x": [0.0, 1.0, 10.0], "y": [0.0, 4.0, 2.0], "timestamp": [0, 60, 120]})

    stops = utils.summarize_stops(data, pd.Series([0, 0, 0], name="cluster"))

    np.testing.assert_allclose(stops[["x", "y"]].iloc[0], [11 / 3, 2])
    medoid = utils.summarize_stops(data, pd.Series([0, 0, 0], name="cluster"), coord_agg="medoid")
    assert medoid[["x", "y"]].iloc[0].tolist() == [1.0, 4.0]


def test_summarize_stops_accepts_positional_passthrough_columns():
    data = pd.DataFrame({"x": [0.0], "y": [0.0], "timestamp": [0], "site": ["home"]})
    labels = pd.Series([0], name="cluster")

    stops = utils.summarize_stops(data, labels, False, None, ["site"])

    assert stops["site"].tolist() == ["home"]


@pytest.mark.parametrize("label", [0, -1])
def test_summarize_stops_rejects_median_method(label):
    data = pd.DataFrame({"x": [0.0], "y": [0.0], "timestamp": [0]})

    with pytest.raises(ValueError, match="Unknown coord_agg: median"):
        utils.summarize_stops(data, pd.Series([label], name="cluster"), coord_agg="median")


def test_summarize_stop_rejects_median_method():
    data = pd.DataFrame({"x": [0.0], "y": [0.0], "timestamp": [0]})

    with pytest.raises(ValueError, match="Unknown coord_agg: median"):
        utils.summarize_stop(data, coord_agg="median")


def test_summarize_stops_measures_geographic_diameter_in_meters():
    # 0.001 degrees of longitude at 60N is about 56 m.
    data = pd.DataFrame({'longitude': [0., 0.001], 'latitude': 60., 'timestamp': [0, 300]})
    stops = utils.summarize_stops(data, pd.Series([0, 0], name='cluster'), complete_output=True)
    assert stops['diameter'].tolist() == [56]
    assert stops['latitude'].tolist() == [60.]


@pytest.mark.parametrize("use_datetime", [False, True])
def test_summarize_stop_durations_in_minutes(use_datetime):
    times = pd.Series([0, 0, 60, 180, 240])
    if use_datetime:
        times = pd.to_datetime(times, unit="s", utc=True)
    data = pd.DataFrame({"when": times})
    labels = pd.Series([4, 4, 7, 7, -1], name="cluster")
    mapping = {"datetime" if use_datetime else "timestamp": "when"}

    durations = utils.summarize_stop_durations(data, labels, traj_cols=mapping)

    assert durations.to_dict() == {4: 0, 7: 2}
    assert pd.api.types.is_integer_dtype(durations.dtype)


def _assert_empty_stop_df(empty_df, expected_columns, expected_dtypes):
    assert empty_df.empty
    # Stop tables produced by NOMAD's detection algorithms retain the cluster label.
    assert list(empty_df.columns) == ["cluster"] + expected_columns
    assert {col: str(dtype) for col, dtype in empty_df.dtypes.items()} == {
        "cluster": "Int64",
        **expected_dtypes,
    }


@pytest.mark.parametrize("keep_col_names", [True, False])
@pytest.mark.parametrize("complete_output", [False, True])
def test_summarize_stops_empty_output_matches_summarized_schema(complete_output, keep_col_names):
    """The no-cluster path must return the schema the summarized path produces."""
    traj_cols = {"timestamp": "timestamp", "x": "x", "y": "y", "ha": "ha"}
    passthrough_cols = ["user_id"]
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180, 240, 300, 360],
            "x": [0.0, 0.1, 0.2, 0.25, 0.3, 5.0, 5.1],
            "y": [0.0, 0.1, 0.2, 0.25, 0.3, 5.0, 5.1],
            "ha": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            "user_id": ["test_user"] * 7,
        }
    )
    kwargs = dict(
        complete_output=complete_output,
        passthrough_cols=passthrough_cols,
        keep_col_names=keep_col_names,
        traj_cols=traj_cols,
    )

    summarized = utils.summarize_stops(
        data, pd.Series([-1, -1, 0, 0, 0, 1, 1], name="cluster"), **kwargs
    )
    empty = utils.summarize_stops(
        data, pd.Series(-1, index=data.index, name="cluster"), **kwargs
    )

    assert not summarized.empty
    assert empty.empty
    assert list(empty.columns) == list(summarized.columns)
    assert empty.dtypes.equals(summarized.dtypes)


@pytest.mark.parametrize(
    "time_col,times",
    [
        pytest.param("timestamp", [0], id="timestamp"),
        pytest.param("datetime", pd.to_datetime([0], unit="s", utc=True), id="datetime"),
    ],
)
def test_summarize_stop_single_ping_reports_no_gap(time_col, times):
    """A one-ping cluster has no gap, and summarizing it must not raise."""
    group = pd.DataFrame({time_col: times, "x": [0.0], "y": [0.0]})

    summary = utils.summarize_stop(
        group, complete_output=True, traj_cols={time_col: time_col, "x": "x", "y": "y"}
    )

    assert summary["duration"] == 0
    assert summary["max_gap"] == 0


@pytest.mark.parametrize(
    "location_values,location_dtype,expected_location",
    [
        pytest.param(["work", "home", "home", None], "string", "home", id="string-location-id"),
        pytest.param([2, 1, 1, None], "Int64", 1, id="integer-location-id"),
    ],
)
def test_summarize_stops_aggregates_passthrough_columns(
    location_values, location_dtype, expected_location
):
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180],
            "x": [0.0, 0.1, 0.2, 0.3],
            "y": [0.0, 0.1, 0.2, 0.3],
            "location_id": pd.Series(location_values, dtype=location_dtype),
            "confidence": pd.Series([0.2, 0.4, 0.6, 0.8], dtype="Float64"),
            "source": pd.Series(["first", "later", "later", "later"], dtype="string"),
        }
    )
    kwargs = {
        "passthrough_cols": ["location_id", "confidence", "source"],
        "passthrough_agg": {
            "location_id": lambda values: values.mode().iat[0] if values.notna().any() else None,
            "confidence": "mean",
        },
        "timestamp": "timestamp",
        "x": "x",
        "y": "y",
    }

    stops = utils.summarize_stops(data, pd.Series([0, 0, 0, 0], name="cluster"), **kwargs)
    empty = utils.summarize_stops(data, pd.Series([-1, -1, -1, -1], name="cluster"), **kwargs)

    assert stops.loc[0, "location_id"] == expected_location
    assert stops.loc[0, "confidence"] == pytest.approx(0.5)
    assert stops.loc[0, "source"] == "first"
    assert list(empty.columns) == list(stops.columns)
    assert empty.dtypes.equals(stops.dtypes)


@pytest.mark.xfail(
    strict=True,
    reason="Custom passthrough aggregations cannot yet declare an output dtype.",
)
def test_summarize_stops_custom_aggregation_can_change_dtype():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180],
            "x": [0.0, 0.1, 0.2, 0.3],
            "y": [0.0, 0.1, 0.2, 0.3],
            "score": pd.Series([0, 1, 2, 3], dtype="Int64"),
        }
    )

    stops = utils.summarize_stops(
        data,
        pd.Series([0, 0, 0, 0], name="cluster"),
        passthrough_cols=["score"],
        passthrough_agg={"score": "mean"},
        timestamp="timestamp",
        x="x",
        y="y",
    )

    assert stops.loc[0, "score"] == pytest.approx(1.5)
    assert stops["score"].dtype == pd.Float64Dtype()


# Tests for _get_empty_stop_df function
def test_get_empty_stop_df_basic():
    """Test _get_empty_stop_df with basic parameters."""
    
    # Test basic case - should match summarize_stop output
    input_columns = ['timestamp', 'longitude', 'latitude']
    empty_df = utils._get_empty_stop_df(
        pd.DataFrame(columns=input_columns),
        complete_output=False,
        passthrough_cols=[],
        traj_cols={'longitude': 'longitude', 'latitude': 'latitude', 'timestamp': 'timestamp'},
        keep_col_names=True,
        is_grid_based=False
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['longitude', 'latitude', 'timestamp', 'duration'],
        {
            'longitude': 'Float64',
            'latitude': 'Float64',
            'timestamp': 'Int64',
            'duration': 'Int64',
        },
    )


def test_get_empty_stop_df_complete_output():
    """Test _get_empty_stop_df with complete_output=True."""
    
    input_columns = ['timestamp', 'longitude', 'latitude']
    empty_df = utils._get_empty_stop_df(
        pd.DataFrame(columns=input_columns),
        complete_output=True,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=False
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'],
        {
            'longitude': 'Float64',
            'latitude': 'Float64',
            'timestamp': 'Int64',
            'diameter': 'Int64',
            'n_pings': 'Int64',
            'end_timestamp': 'Int64',
            'duration': 'Int64',
            'max_gap': 'Int64',
        },
    )


@pytest.mark.parametrize(
    "identifier_value,identifier_dtype",
    [
        pytest.param("test-id", "string", id="string-identifiers"),
        pytest.param(1, "Int64", id="integer-identifiers"),
    ],
)
def test_get_empty_stop_df_with_passthrough(identifier_value, identifier_dtype):
    """Test _get_empty_stop_df with passthrough columns."""

    data = pd.DataFrame({
        'timestamp': pd.Series([0], dtype='Int64'),
        'longitude': pd.Series([0], dtype='Float64'),
        'latitude': pd.Series([0], dtype='Float64'),
        'user_id': pd.Series([identifier_value], dtype=identifier_dtype),
        'location_id': pd.Series([identifier_value], dtype=identifier_dtype),
    })
    empty_df = utils._get_empty_stop_df(
        data,
        complete_output=False,
        passthrough_cols=['user_id', 'location_id'],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=False
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['longitude', 'latitude', 'timestamp', 'duration', 'user_id', 'location_id'],
        {
            'longitude': 'Float64',
            'latitude': 'Float64',
            'timestamp': 'Int64',
            'duration': 'Int64',
            'user_id': identifier_dtype,
            'location_id': identifier_dtype,
        },
    )


def test_get_empty_stop_df_xy_coordinates():
    """Test _get_empty_stop_df with x,y coordinates."""
    
    input_columns = ['timestamp', 'x', 'y']
    empty_df = utils._get_empty_stop_df(
        pd.DataFrame(columns=input_columns),
        complete_output=False,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=False,
        x='x',
        y='y'
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['x', 'y', 'timestamp', 'duration'],
        {
            'x': 'Float64',
            'y': 'Float64',
            'timestamp': 'Int64',
            'duration': 'Int64',
        },
    )


def test_get_empty_stop_df_custom_traj_cols():
    """Test _get_empty_stop_df with custom traj_cols."""
    
    traj_cols = {
        'timestamp': 'unix_timestamp',
        'longitude': 'lon',
        'latitude': 'lat'
    }
    
    input_columns = ['unix_timestamp', 'lon', 'lat']
    empty_df = utils._get_empty_stop_df(
        pd.DataFrame(columns=input_columns),
        complete_output=False,
        passthrough_cols=[],
        traj_cols=traj_cols,
        keep_col_names=True,
        is_grid_based=False
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['lon', 'lat', 'unix_timestamp', 'duration'],
        {
            'lon': 'Float64',
            'lat': 'Float64',
            'unix_timestamp': 'Int64',
            'duration': 'Int64',
        },
    )


@pytest.mark.parametrize(
    "location_value,location_dtype",
    [
        pytest.param("test-location", "string", id="string-location-id"),
        pytest.param(1, "Int64", id="integer-location-id"),
    ],
)
def test_get_empty_stop_df_grid_based(location_value, location_dtype):
    """Test _get_empty_stop_df for grid-based summarization."""

    data = pd.DataFrame({
        'timestamp': pd.Series([0], dtype='Int64'),
        'location_id': pd.Series([location_value], dtype=location_dtype),
    })
    empty_df = utils._get_empty_stop_df(
        data,
        complete_output=False,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=True
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['timestamp', 'duration', 'location_id'],
        {
            'timestamp': 'Int64',
            'duration': 'Int64',
            'location_id': location_dtype,
        },
    )


@pytest.mark.parametrize(
    "location_value,location_dtype",
    [
        pytest.param("test-location", "string", id="string-location-id"),
        pytest.param(1, "Int64", id="integer-location-id"),
    ],
)
def test_get_empty_stop_df_grid_based_complete(location_value, location_dtype):
    """Test _get_empty_stop_df for grid-based with complete output."""

    data = pd.DataFrame({
        'timestamp': pd.Series([0], dtype='Int64'),
        'location_id': pd.Series([location_value], dtype=location_dtype),
    })
    empty_df = utils._get_empty_stop_df(
        data,
        complete_output=True,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=True
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['timestamp', 'duration', 'end_timestamp', 'n_pings', 'max_gap', 'location_id'],
        {
            'timestamp': 'Int64',
            'duration': 'Int64',
            'end_timestamp': 'Int64',
            'n_pings': 'Int64',
            'max_gap': 'Int64',
            'location_id': location_dtype,
        },
    )


@pytest.mark.parametrize(
    "location_value,location_dtype",
    [
        pytest.param("test-location", "string", id="string-location-id"),
        pytest.param(1, "Int64", id="integer-location-id"),
    ],
)
def test_get_empty_stop_df_grid_based_with_geometry(location_value, location_dtype):
    """Test _get_empty_stop_df for grid-based with geometry."""

    data = pd.DataFrame({
        'timestamp': pd.Series([0], dtype='Int64'),
        'location_id': pd.Series([location_value], dtype=location_dtype),
        'geometry': pd.Series([None], dtype='object'),
    })
    empty_df = utils._get_empty_stop_df(
        data,
        complete_output=False,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=True,
        is_grid_based=True
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['timestamp', 'duration', 'location_id', 'geometry'],
        {
            'timestamp': 'Int64',
            'duration': 'Int64',
            'location_id': location_dtype,
            'geometry': 'object',
        },
    )


def test_get_empty_stop_df_keep_col_names_false():
    """Test _get_empty_stop_df with keep_col_names=False."""
    
    input_columns = ['timestamp', 'longitude', 'latitude']
    empty_df = utils._get_empty_stop_df(
        pd.DataFrame(columns=input_columns),
        complete_output=False,
        passthrough_cols=[],
        traj_cols=None,
        keep_col_names=False,
        is_grid_based=False
    )
    
    _assert_empty_stop_df(
        empty_df,
        ['longitude', 'latitude', 'start_timestamp', 'duration'],
        {
            'longitude': 'Float64',
            'latitude': 'Float64',
            'start_timestamp': 'Int64',
            'duration': 'Int64',
        },
    )


def test_has_overlapping_stops_timestamp_detects_overlap():
    stops = pd.DataFrame(
        {
            "start_timestamp": [0, 100, 220],
            "duration": [2, 2, 1],
        }
    )

    assert utils.has_overlapping_stops(stops) is True


def test_has_overlapping_stops_timestamp_no_overlap_at_boundary():
    stops = pd.DataFrame(
        {
            "start_timestamp": [0, 120, 180],
            "duration": [2, 1, 1],
        }
    )

    assert utils.has_overlapping_stops(stops) is False


def test_has_overlapping_stops_datetime_with_end_columns():
    starts = pd.to_datetime(["2025-01-01 00:00:00", "2025-01-01 00:03:00"])
    ends = pd.to_datetime(["2025-01-01 00:04:00", "2025-01-01 00:06:00"])
    stops = pd.DataFrame({"start_datetime": starts, "end_datetime": ends})

    assert utils.has_overlapping_stops(stops) is True


def test_has_overlapping_stops_raises_without_end_or_duration():
    stops = pd.DataFrame({"start_timestamp": [0, 60, 120]})

    with pytest.raises(ValueError, match=r"Missing required \(end or duration\)"):
        utils.has_overlapping_stops(stops)
