import pandas as pd
import pytest

from nomad.constants import DEFAULT_SCHEMA
from nomad.stop_detection.postprocessing import (
    _merge_stops_from_agg,
    fill_timestamp_gaps,
    merge_stops,
)


def test_fill_timestamp_gaps_adds_unassigned_intervals():
    stops = pd.DataFrame(
        {
            'cluster': [0, 1],
            'x': [1.0, 2.0],
            'y': [1.0, 2.0],
            'start_timestamp': [600, 1800],
            'duration': [10, 10],
            'building_id': ['home', 'work'],
        }
    )

    result = fill_timestamp_gaps(0, 3000, stops)

    assert result['start_timestamp'].tolist() == [0, 600, 1200, 1800, 2400]
    assert result['duration'].tolist() == [10, 10, 10, 10, 10]
    assert result['building_id'].tolist() == [
        'None', 'home', 'None', 'work', 'None'
    ]


def test_fill_timestamp_gaps_returns_empty_input_unchanged():
    stops = pd.DataFrame(
        columns=['start_timestamp', 'duration', 'building_id']
    )

    result = fill_timestamp_gaps(0, 600, stops)

    pd.testing.assert_frame_equal(result, stops)
    assert result is not stops


def test_fill_timestamp_gaps_does_not_add_rows_without_gaps():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 600],
            'duration': [10, 10],
            'building_id': ['home', 'work'],
        }
    )

    result = fill_timestamp_gaps(0, 1200, stops)

    pd.testing.assert_frame_equal(result, stops)


def test_merge_stops_merges_same_location_with_short_gap():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 35 * 60],
            'duration': [30, 20],
            'location_id': [4, 4],
        },
        index=[10, 20],
    )

    merged = merge_stops(stops)

    assert merged.index.tolist() == [10]
    assert merged.iloc[0].to_dict() == {
        'cluster': 0,
        'start_timestamp': 0,
        'location_id': 4,
        'duration': 55,
    }


def test_merge_stops_relabels_all_ping_rows():
    pings = pd.DataFrame(
        {
            'timestamp': [0, 30, 90, 120, 135],
            'location_id': [4, 4, 4, 8, 8],
        }
    )

    merged = merge_stops(pings, time_thresh=0.5)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0, 0, 1, 2, 2]))


def test_merge_stops_relabels_pings_with_duplicate_indexes():
    pings = pd.DataFrame(
        {'timestamp': [0, 60, 1200, 1260], 'location_id': [4, 4, 4, 4]},
        index=[0, 1, 0, 1],
    )

    merged = merge_stops(pings, time_thresh=10)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0, 0, 1, 1]))


def test_merge_stops_custom_method_overrides_time_thresh():
    pings = pd.DataFrame(
        {'timestamp': [0, 60], 'location_id': [4, 4]}
    )

    def custom_algorithm(data, time_thresh, traj_cols):
        return data.assign(cluster=time_thresh)

    result = merge_stops(
        pings,
        time_thresh=60,
        method='custom',
        algorithm=custom_algorithm,
        algorithm_kwargs={'time_thresh': 5},
    )

    pd.testing.assert_frame_equal(result, pings.assign(cluster=[5, 5]))


def test_merge_stops_requires_custom_method_for_algorithm():
    pings = pd.DataFrame(
        {'timestamp': [0, 60], 'location_id': [4, 4]}
    )

    with pytest.raises(ValueError, match="method='custom'"):
        merge_stops(pings, algorithm=lambda data: data)


def test_merge_stops_ping_table_keeps_single_ping():
    pings = pd.DataFrame({'timestamp': [0], 'location_id': [4]})

    merged = merge_stops(pings)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0]))


def test_merge_stops_rejects_multiple_users_in_ping_table():
    pings = pd.DataFrame(
        {
            'user_id': ['a', 'b'],
            'timestamp': [0, 60],
            'location_id': [4, 4],
        }
    )

    with pytest.raises(ValueError, match='one user per call'):
        merge_stops(pings)


@pytest.mark.parametrize('time_col', ['datetime', 'start_datetime'])
def test_merge_stops_supports_datetime_pings(time_col):
    pings = pd.DataFrame(
        {
            time_col: pd.to_datetime(
                ['2026-01-01 09:00', '2026-01-01 09:05', '2026-01-01 09:20']
            ),
            'location_id': [4, 4, 4],
        }
    )

    merged = merge_stops(pings, time_thresh=10)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0, 0, 1]))


def test_merge_stops_ping_table_supports_custom_columns_without_mutation():
    pings = pd.DataFrame(
        {
            'recorded_at': [0, 60],
            'building': ['home', 'home'],
        }
    )
    original = pings.copy()

    merged = merge_stops(
        pings,
        traj_cols={'timestamp': 'recorded_at', 'location_id': 'building'},
    )

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0, 0]))
    pd.testing.assert_frame_equal(pings, original)


@pytest.mark.parametrize('options', [
    {'traj_cols': {'start_timestamp': 'recorded_at'}},
    {'start_timestamp': 'recorded_at'},
])
def test_merge_stops_prefers_mapped_ping_time_to_defaults(options):
    pings = pd.DataFrame({
        'timestamp': [120, 0],
        'datetime': pd.to_datetime(['2026-01-01 09:00', '2026-01-01 09:20']),
        'recorded_at': [0, 30],
        'location_id': [4, 4],
    })

    merged = merge_stops(pings, time_thresh=1, **options)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=[0, 0]))


@pytest.mark.parametrize('method, expected', [
    ('break', [0, -1, 1, -1, -1]),
    ('ignore', [7, -1, 7, -1, -1]),
])
def test_merge_stops_custom_labels_respect_unassigned_pings(method, expected):
    pings = pd.DataFrame({
        'timestamp': [0, 30, 60, 90, 120],
        'location_id': [4, pd.NA, 4, -1, '-1'],
    }, index=[10, 10, 20, 30, 30])

    def custom_algorithm(data, time_thresh, traj_cols):
        return pd.Series(7, index=data.index)

    merged = merge_stops(
        pings, method='custom', algorithm=custom_algorithm, merge_stop_method=method,
    )

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=expected))


@pytest.mark.parametrize(
    'method, labels',
    [('break', [0, -1, 1, -1]), ('ignore', [0, -1, 0, -1])],
)
def test_merge_stops_keeps_unassigned_ping_rows(method, labels):
    pings = pd.DataFrame({
        'start_timestamp': [0, 60, 120, 180],
        'location_id': [4, pd.NA, 4, pd.NA],
        'cluster': [0, -1, 1, -1],
    }, index=[10, 10, 20, 30])

    merged = merge_stops(data=pings, merge_stop_method=method)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=labels))


@pytest.mark.parametrize(
    'method, labels',
    [('break', [-1, -1, 0, 0, -1, 1]), ('ignore', [-1, -1, 0, 0, -1, 0])],
)
def test_merge_stops_keeps_outlier_location_pings_unassigned(method, labels):
    pings = pd.DataFrame({
        'timestamp': [0, 60, 120, 180, 240, 300],
        'location_cluster': [-1, -1, 3, 3, -1, 3],
    })

    merged = merge_stops(pings, location_col='location_cluster', merge_stop_method=method)

    pd.testing.assert_frame_equal(merged, pings.assign(cluster=labels))


def test_merge_stops_preserves_large_integer_location_ids():
    location = 2**54
    pings = pd.DataFrame({
        'timestamp': [0, 60, 120, 180],
        'location_id': [location, -1, location, location + 1],
    })

    pd.testing.assert_frame_equal(merge_stops(pings), pings.assign(cluster=[0, -1, 1, 2]))


def test_merge_stops_merges_gap_equal_to_threshold():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 40 * 60],
            'duration': [30, 20],
            'location_id': [4, 4],
        }
    )

    merged = merge_stops(stops, time_thresh=10)

    assert len(merged) == 1
    assert merged['duration'].tolist() == [60]


def test_merge_stops_keeps_gap_above_threshold_separate():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 41 * 60],
            'duration': [30, 20],
            'location_id': [4, 4],
        }
    )

    merged = merge_stops(stops, time_thresh=10)

    assert len(merged) == 2
    assert merged['duration'].tolist() == [30, 20]


def test_merge_stops_keeps_different_locations_separate():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 35 * 60],
            'duration': [30, 20],
            'location_id': [4, 8],
        }
    )

    merged = merge_stops(stops)

    assert merged['location_id'].tolist() == [4, 8]


def test_merge_stops_rejects_multiple_users():
    stops = pd.DataFrame(
        {
            'user_id': ['a', 'b'],
            'start_timestamp': [0, 60],
            'duration': [30, 30],
            'location_id': [4, 4],
        }
    )

    with pytest.raises(ValueError, match='one user per call'):
        merge_stops(stops)


def test_merge_stops_supports_missing_user_ids():
    stops = pd.DataFrame(
        {
            'user_id': [pd.NA, pd.NA],
            'start_timestamp': [0, 15 * 60],
            'duration': [10, 10],
            'location_id': [4, 4],
        }
    )

    merged = merge_stops(stops)

    assert len(merged) == 1
    assert merged['duration'].tolist() == [25]


def test_merge_stops_merges_multiple_consecutive_stops():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 35 * 60, 60 * 60],
            'duration': [30, 20, 15],
            'location_id': [4, 4, 4],
        }
    )

    merged = merge_stops(stops)

    assert len(merged) == 1
    assert merged['duration'].tolist() == [75]


def test_merge_stops_uses_furthest_end_for_nested_intervals():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 10 * 60, 25 * 60],
            'end_timestamp': [30 * 60, 20 * 60, 40 * 60],
            'location_id': [4, 4, 4],
        }
    )

    merged = merge_stops(stops, time_thresh=5)

    assert len(merged) == 1
    assert merged['start_timestamp'].tolist() == [0]
    assert merged['end_timestamp'].tolist() == [40 * 60]


def test_merge_stops_supports_datetime_and_explicit_end():
    stops = pd.DataFrame(
        {
            'start_datetime': pd.to_datetime(
                ['2026-01-01 09:00', '2026-01-01 09:35']
            ),
            'end_datetime': pd.to_datetime(
                ['2026-01-01 09:30', '2026-01-01 10:00']
            ),
            'location_id': [4, 4],
        }
    )

    merged = merge_stops(stops)

    assert len(merged) == 1
    assert merged['start_datetime'].iloc[0] == pd.Timestamp('2026-01-01 09:00')
    assert merged['end_datetime'].iloc[0] == pd.Timestamp('2026-01-01 10:00')


def test_merge_stops_supports_custom_column_mappings():
    stops = pd.DataFrame(
        {
            'person': ['a', 'a'],
            'started': [0, 35 * 60],
            'minutes': [30, 20],
            'destination': [4, 4],
        }
    )
    traj_cols = {
        'user_id': 'person',
        'start_timestamp': 'started',
        'duration': 'minutes',
        'location_id': 'destination',
    }

    merged = merge_stops(stops, traj_cols=traj_cols)

    assert merged.iloc[0].to_dict() == {
        'cluster': 0,
        'started': 0,
        'destination': 4,
        'person': 'a',
        'minutes': 55,
    }


def test_merge_stops_requires_monotonic_start_times():
    stops = pd.DataFrame(
        {
            'start_timestamp': [35 * 60, 0],
            'duration': [20, 30],
            'location_id': [4, 4],
        },
        index=[20, 10],
    )

    with pytest.raises(ValueError, match='monotonically increasing'):
        merge_stops(stops)


@pytest.mark.parametrize(
    'unknown, merge_stop_method',
    [(pd.NA, 'break'), (float('nan'), 'ignore'), (-1, 'ignore'), ('-1', 'break')],
)
def test_merge_stops_keeps_unattributed_stops(unknown, merge_stop_method):
    stops = pd.DataFrame({
        'cluster': [0, -1, 2, 3, 4, 5, 6, 7],
        'start_timestamp': range(0, 480, 60),
        'end_timestamp': range(60, 540, 60),
        'location_cluster': [0, unknown, unknown, unknown, 0, 0, 1, 0],
        'duration': [1] * 8,
    })

    merged = merge_stops(
        stops, location_col='location_cluster', merge_stop_method=merge_stop_method,
    )
    relabeling = _merge_stops_from_agg(
        stops, DEFAULT_SCHEMA, 'start_timestamp', False,
        return_relabeling=True, merge_col='location_cluster',
    )

    expected = stops.drop(index=5).assign(cluster=range(7))
    expected.loc[4, ['end_timestamp', 'duration']] = [360, 2]
    pd.testing.assert_frame_equal(merged, expected)
    pd.testing.assert_series_equal(
        relabeling,
        pd.Series([0, 1, 2, 3, 4, 4, 5, 6], index=stops['cluster'], name='cluster'),
    )


def test_merge_stops_returns_empty_input_as_supplied():
    stops = pd.DataFrame(
        columns=['start_timestamp', 'duration', 'location_id']
    )

    merged = merge_stops(stops)

    assert merged is stops


def test_merge_stops_does_not_mutate_input():
    stops = pd.DataFrame(
        {
            'start_timestamp': [0, 35 * 60],
            'duration': [30, 20],
            'location_id': [4, 4],
        }
    )
    original = stops.copy()

    merge_stops(data=stops)

    pd.testing.assert_frame_equal(stops, original)


def test_merge_stops_requires_end_or_duration():
    stops = pd.DataFrame({'start_timestamp': [0], 'location_id': [4]})

    with pytest.raises(ValueError, match='either a matching end time or duration'):
        merge_stops(stops, is_stop_table=True)


def test_merge_stops_requires_location_column():
    stops = pd.DataFrame({'start_timestamp': [0], 'duration': [10]})

    with pytest.raises(KeyError, match='location_id'):
        merge_stops(stops)
