import pandas as pd
import geopandas as gpd
import pygeohash as gh
import pytest
from pathlib import Path
import nomad.io.base as loader
from nomad import filters
from nomad.stop_detection.density_algs import (
    dbstop,
    dbstop_labels,
    dbstop_labels_per_user,
    dbstop_per_user,
    hdbscan_labels,
    hdbscan_labels_per_user,
    seqscan,
    seqscan_labels,
    seqscan_labels_per_user,
    seqscan_per_user,
    st_hdbscan,
    st_hdbscan_per_user,
    ta_dbscan,
    ta_dbscan_labels,
    ta_dbscan_labels_per_user,
    ta_dbscan_per_user,
)
from nomad.stop_detection.sequential_algs import (
    detect_stops,
    detect_stops_labels,
    detect_stops_labels_per_user,
    detect_stops_per_user,
    grid_based,
    grid_based_labels,
    lachesis,
    lachesis_labels,
    lachesis_labels_per_user,
    lachesis_per_user,
    soc,
    soc_labels,
    soc_labels_per_user,
    soc_per_user,
    soc_vectorized_labels,
)
from nomad.stop_detection.infostop import (
    infostop,
    infostop_labels,
    infostop_labels_per_user,
    infostop_per_user,
)
from nomad.stop_detection import utils
from nomad.stop_detection.preprocessing import _find_neighbors
from nomad.stop_detection.utils import has_overlapping_stops
from pandas.api.types import is_integer_dtype
import numpy as np


@pytest.mark.parametrize("stop_detection_alg", [ta_dbscan_labels, dbstop_labels])
def test_density_labels_filter_short_stops(two_stop_traj, stop_detection_alg):
    # Keep a 90-second stop followed by a 9.5-minute stop, preserving input indices.
    data = pd.concat([two_stop_traj.iloc[:4], two_stop_traj.iloc[20:]])
    kwargs = dict(dist_thresh=30, min_pts=2, time_thresh=5)
    result = stop_detection_alg(data, return_cores=True, dur_min=5, **kwargs)

    assert result.index.equals(data.index)
    assert result["cluster"].tolist() == [-1] * 4 + [1] * 20
    assert (result["core"].iloc[:4] == -1).all()
    assert result["promotion_time"].iloc[:4].isna().all()
    pd.testing.assert_series_equal(stop_detection_alg(data, dur_min=5, **kwargs), result["cluster"])
    assert stop_detection_alg(data, **kwargs).tolist() == [0] * 4 + [1] * 20
    assert stop_detection_alg(data, dur_min=0, **kwargs).tolist() == [0] * 4 + [1] * 20
    assert (stop_detection_alg(data, dur_min=10, **kwargs) == -1).all()


@pytest.mark.parametrize("stop_detection_alg,alg_per_user,alg_labels", [
    (ta_dbscan, ta_dbscan_per_user, ta_dbscan_labels_per_user),
    (dbstop, dbstop_per_user, dbstop_labels_per_user),
])
def test_density_duration_forwarding(two_stop_traj, stop_detection_alg, alg_per_user, alg_labels):
    data = two_stop_traj.iloc[:4].assign(uid="a")
    kwargs = dict(dist_thresh=30, min_pts=2, time_thresh=5, dur_min=1,
                  traj_cols={"user_id": "uid"})

    # The stop meets the one-minute threshold.
    assert stop_detection_alg(data, **kwargs)["duration"].tolist() == [1]
    assert alg_per_user(data, **kwargs)["duration"].tolist() == [1]
    assert alg_labels(data, **kwargs).tolist() == [0] * 4
    kwargs.pop("dur_min")
    assert stop_detection_alg(data, **kwargs)["duration"].tolist() == [1]
    assert alg_per_user(data, **kwargs)["duration"].tolist() == [1]
    assert alg_labels(data, **kwargs).tolist() == [0] * 4


@pytest.fixture
def stop_test_params():
    gap_minutes = 10
    return {
        "gap_minutes": gap_minutes,
        "dt_max": gap_minutes - 1,
        "delta_roam": 30,
        "dist_thresh": 30,
        "bad_delta_roam": 0.01,
        "min_pts": 2,
        "min_cluster_size": 2,
    }


@pytest.fixture
def shared_algo_registry():
    return {
        "lachesis": {
            "label_fn": lachesis_labels,
            "stop_fn": lachesis,
            "extra_kwargs": {},
        },
        "sequential-sliding": {
            "label_fn": detect_stops_labels,
            "stop_fn": detect_stops,
            "extra_kwargs": {"method": "sliding"},
        },
        "sequential-centroid": {
            "label_fn": detect_stops_labels,
            "stop_fn": detect_stops,
            "extra_kwargs": {"method": "centroid"},
        },
        "sequential-medoid": {
            "label_fn": detect_stops_labels,
            "stop_fn": detect_stops,
            "extra_kwargs": {"method": "medoid"},
        },
    }


@pytest.fixture
def coordinate_label_case_registry(stop_test_params):
    dt_max = stop_test_params["dt_max"]
    dist_thresh = stop_test_params["dist_thresh"]
    min_pts = stop_test_params["min_pts"]
    return {
        "sequential-sliding": {
            "fn": detect_stops_labels,
            "single_kwargs": {"dt_max": dt_max, "delta_roam": dist_thresh, "dur_min": 5, "method": "sliding"},
            "two_stop_kwargs": {"dt_max": 5, "delta_roam": dist_thresh, "dur_min": 5, "method": "sliding"},
        },
        "sequential-centroid": {
            "fn": detect_stops_labels,
            "single_kwargs": {"dt_max": dt_max, "delta_roam": dist_thresh, "dur_min": 5, "method": "centroid"},
            "two_stop_kwargs": {"dt_max": 5, "delta_roam": dist_thresh, "dur_min": 5, "method": "centroid"},
        },
        "sequential-medoid": {
            "fn": detect_stops_labels,
            "single_kwargs": {"dt_max": dt_max, "delta_roam": dist_thresh, "dur_min": 5, "method": "medoid"},
            "two_stop_kwargs": {"dt_max": 5, "delta_roam": dist_thresh, "dur_min": 5, "method": "medoid"},
        },
        "lachesis": {
            "fn": lachesis_labels,
            "single_kwargs": {"dt_max": dt_max, "delta_roam": dist_thresh, "dur_min": 5},
            "two_stop_kwargs": {"dt_max": 5, "delta_roam": dist_thresh, "dur_min": 5},
        },
        "soc": {
            "fn": soc_labels,
            "two_stop_kwargs": {"delta_roam": dist_thresh, "dur_min": 5},
        },
        "dbstop": {
            "fn": dbstop_labels,
            "single_kwargs": {"time_thresh": dt_max, "dist_thresh": dist_thresh, "min_pts": min_pts},
            "two_stop_kwargs": {"time_thresh": 5, "dist_thresh": dist_thresh, "min_pts": 3},
        },
        "tadbscan": {
            "fn": ta_dbscan_labels,
            "single_kwargs": {"time_thresh": dt_max, "dist_thresh": dist_thresh, "min_pts": min_pts},
            "two_stop_kwargs": {"time_thresh": 5, "dist_thresh": dist_thresh, "min_pts": 3},
        },
        "seqscan": {
            "fn": seqscan_labels,
            "single_kwargs": {"time_thresh": dt_max, "dist_thresh": dist_thresh, "min_pts": min_pts, "dur_min": 5},
            "two_stop_kwargs": {"time_thresh": 5, "dist_thresh": dist_thresh, "min_pts": 3, "dur_min": 5},
        },
        "hdbscan": {
            "fn": hdbscan_labels,
            "single_kwargs": {"time_thresh": dt_max, "min_pts": min_pts, "min_cluster_size": 2, "dur_min": 5},
            "two_stop_kwargs": {"time_thresh": 5, "min_pts": 3, "min_cluster_size": 3, "dur_min": 5},
        },
        "infostop": {
            "fn": infostop_labels,
            "single_kwargs": {"dt_max": dt_max, "r1": dist_thresh, "r2": dist_thresh, "dur_min": 5},
            "two_stop_kwargs": {"dt_max": 5, "r1": dist_thresh, "r2": dist_thresh, "dur_min": 5},
        },
    }


@pytest.fixture
def fallback_label_case_registry(stop_test_params):
    dt_max = stop_test_params["dt_max"]
    dist_thresh = stop_test_params["dist_thresh"]
    min_pts = stop_test_params["min_pts"]
    return {
        "tadbscan": {
            "fn": ta_dbscan_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
        },
        "dbstop": {
            "fn": dbstop_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
        },
        "seqscan": {
            "fn": seqscan_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
        },
    }


@pytest.fixture
def overlap_stop_case_registry():
    return {
        "tadbscan": {
            "fn": ta_dbscan,
            "kwargs": {"dist_thresh": 45, "min_pts": 2, "time_thresh": 60, "dur_min": 3},
            "traj_cols": {"timestamp": "unix_timestamp", "x": "x", "y": "y"},
        },
        "dbstop": {
            "fn": dbstop,
            "kwargs": {"dist_thresh": 45, "min_pts": 2, "time_thresh": 60, "dur_min": 3},
            "traj_cols": {"timestamp": "unix_timestamp", "x": "x", "y": "y"},
        },
        "seqscan": {
            "fn": seqscan,
            "kwargs": {"dist_thresh": 45, "min_pts": 2, "time_thresh": 60, "dur_min": 3},
            "traj_cols": {"timestamp": "unix_timestamp", "x": "x", "y": "y"},
        },
        "hdbscan": {
            "fn": st_hdbscan,
            "kwargs": {"time_thresh": 60, "min_pts": 2, "min_cluster_size": 2, "dur_min": 3},
            "traj_cols": {"timestamp": "unix_timestamp", "x": "x", "y": "y"},
        },
    }


@pytest.fixture
def latlon_xy_consistency_case_registry():
    return {
        "sequential": {
            "fn": detect_stops,
            "kwargs": {},
        },
        "lachesis": {
            "fn": lachesis,
            "kwargs": {
                # Required argument; other behavior uses implementation defaults.
                "delta_roam": 100,
            },
        },
        "soc": {
            "fn": soc,
            "kwargs": {"delta_roam": 50},
        },
        "dbstop": {
            "fn": dbstop,
            "kwargs": {
                # Required args; keep notebook-like dbstop settings.
                "time_thresh": 60,
                "dist_thresh": 8,
                "min_pts": 3,
            },
        },
        "tadbscan": {
            "fn": ta_dbscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 45,
                "min_pts": 2,
            },
        },
        "seqscan": {
            "fn": seqscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 45,
                "min_pts": 2,
            },
        },
        "hdbscan": {
            "fn": st_hdbscan,
            "kwargs": {
                "time_thresh": 60,
            },
        },
        "infostop": {
            "fn": infostop,
            "kwargs": {"r1": 20, "r2": 30},
        },
    }


@pytest.fixture
def latlon_xy_label_consistency_case_registry():
    return {
        "tadbscan-labels": {
            "fn": ta_dbscan_labels,
            "kwargs": {"dist_thresh": 45, "min_pts": 2, "time_thresh": 60},
        },
        "dbstop-labels": {
            "fn": dbstop_labels,
            "kwargs": {"dist_thresh": 8, "min_pts": 3, "time_thresh": 60},
        },
        "seqscan-labels": {
            "fn": seqscan_labels,
            "kwargs": {"dist_thresh": 45},
        },
        "hdbscan-labels": {
            "fn": hdbscan_labels,
            "kwargs": {"time_thresh": 60},
        },
    }


@pytest.fixture
def label_concat_case_registry(stop_test_params):
    dt_max = stop_test_params["dt_max"]
    dist_thresh = stop_test_params["dist_thresh"]
    min_pts = stop_test_params["min_pts"]
    return {
        "dbstop": {
            "fn": dbstop_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": True,
        },
        "tadbscan": {
            "fn": ta_dbscan_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": True,
        },
        "seqscan": {
            "fn": seqscan_labels,
            "kwargs": {"dist_thresh": dist_thresh, "min_pts": min_pts, "time_thresh": dt_max},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": True,
        },
        "lachesis": {
            "fn": lachesis_labels,
            "kwargs": {"delta_roam": dist_thresh, "dt_max": dt_max, "dur_min": 5},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": False,
        },
        "soc": {
            "fn": soc_labels,
            "kwargs": {"delta_roam": dist_thresh, "dur_min": 5},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": False,
        },
        "sequential": {
            "fn": detect_stops_labels,
            "kwargs": {"delta_roam": dist_thresh, "dt_max": dt_max, "dur_min": 5, "method": "sliding"},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": False,
        },
        "hdbscan": {
            "fn": hdbscan_labels,
            "kwargs": {"time_thresh": dt_max, "min_pts": min_pts, "min_cluster_size": 2, "dur_min": 5},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": True,
        },
        "infostop": {
            "fn": infostop_labels,
            "kwargs": {"r1": dist_thresh, "r2": dist_thresh, "dt_max": dt_max, "dur_min": 5},
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
            "supports_return_cores": False,
        },
        "grid-based": {
            "fn": grid_based_labels,
            "kwargs": {"time_thresh": dt_max, "min_cluster_size": 2, "dur_min": 5},
            "traj_cols": {"timestamp": "timestamp", "location_id": "location_id"},
            "supports_return_cores": False,
        },
    }


@pytest.fixture
def stop_df_schema_case_registry():
    return {
        "sequential": {
            "fn": detect_stops,
            "kwargs": {},
        },
        "lachesis": {
            "fn": lachesis,
            "kwargs": {"delta_roam": 100},
        },
        "soc": {
            "fn": soc,
            "kwargs": {"delta_roam": 50},
        },
        "dbstop": {
            "fn": dbstop,
            "kwargs": {"time_thresh": 60, "dist_thresh": 8, "min_pts": 3},
        },
        "tadbscan": {
            "fn": ta_dbscan,
            "kwargs": {"time_thresh": 60, "dist_thresh": 45, "min_pts": 2},
        },
        "seqscan": {
            "fn": seqscan,
            "kwargs": {"time_thresh": 60, "dist_thresh": 45, "min_pts": 2},
        },
        "hdbscan": {
            "fn": st_hdbscan,
            "kwargs": {"time_thresh": 60},
        },
        "infostop": {
            "fn": infostop,
            "kwargs": {"r1": 20, "r2": 30},
        },
    }


@pytest.fixture
def per_user_wrapper_case_registry():
    return {
        "dbstop": {
            "stop_fn": dbstop_per_user,
            "label_fn": dbstop_labels_per_user,
            "single_user_label_fn": dbstop_labels,
            "kwargs": {"dist_thresh": 100, "min_pts": 2, "time_thresh": 60},
        },
        "tadbscan": {
            "stop_fn": ta_dbscan_per_user,
            "label_fn": ta_dbscan_labels_per_user,
            "single_user_label_fn": ta_dbscan_labels,
            "kwargs": {"dist_thresh": 100, "min_pts": 2, "time_thresh": 60},
        },
        "seqscan": {
            "stop_fn": seqscan_per_user,
            "label_fn": seqscan_labels_per_user,
            "single_user_label_fn": seqscan_labels,
            "kwargs": {"dist_thresh": 100, "min_pts": 2, "time_thresh": 60},
        },
        "hdbscan": {
            "stop_fn": st_hdbscan_per_user,
            "label_fn": hdbscan_labels_per_user,
            "single_user_label_fn": hdbscan_labels,
            "kwargs": {"time_thresh": 60, "min_pts": 2, "min_cluster_size": 2, "dur_min": 5},
        },
        "lachesis": {
            "stop_fn": lachesis_per_user,
            "label_fn": lachesis_labels_per_user,
            "single_user_label_fn": lachesis_labels,
            "kwargs": {"dt_max": 60, "delta_roam": 100, "dur_min": 5},
        },
        "soc": {
            "stop_fn": soc_per_user,
            "label_fn": soc_labels_per_user,
            "single_user_label_fn": soc_labels,
            "kwargs": {"delta_roam": 50, "dur_min": 5},
        },
        "sequential": {
            "stop_fn": detect_stops_per_user,
            "label_fn": detect_stops_labels_per_user,
            "single_user_label_fn": detect_stops_labels,
            "kwargs": {"dt_max": 60, "delta_roam": 100, "dur_min": 5, "method": "sliding"},
        },
        "infostop": {
            "stop_fn": infostop_per_user,
            "label_fn": infostop_labels_per_user,
            "single_user_label_fn": infostop_labels,
            "kwargs": {"r1": 20, "r2": 30, "dt_max": 60, "dur_min": 5},
        },
    }


@pytest.fixture
def stop_df_schema_input_case_registry():
    return {
        "xy-timestamp": {
            "cols": ["timestamp", "x", "y"],
            "traj_cols": {"timestamp": "timestamp", "x": "x", "y": "y"},
        },
        "latlon-timestamp": {
            "cols": ["timestamp", "longitude", "latitude"],
            "traj_cols": {"timestamp": "timestamp", "longitude": "longitude", "latitude": "latitude"},
        },
        "xy-datetime": {
            "cols": ["local_datetime", "x", "y"],
            "traj_cols": {"datetime": "local_datetime", "x": "x", "y": "y"},
        },
        "latlon-datetime": {
            "cols": ["local_datetime", "longitude", "latitude"],
            "traj_cols": {"datetime": "local_datetime", "longitude": "longitude", "latitude": "latitude"},
        },
    }

@pytest.fixture
def simple_traj(stop_test_params):
    times = pd.date_range("2025-01-01 00:00", periods=6, freq="1min").tolist()
    
    times += [times[-1] + pd.Timedelta(minutes=stop_test_params["gap_minutes"])] # add a big gap and new point

    coords = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    df = pd.DataFrame({
        "x": coords, "y": coords,
        "datetime": times,
    })
    
    df["tz_offset"] = 0
    return df

@pytest.fixture(scope="module")
def agent_traj_ground_truth():
    test_dir = Path(__file__).resolve().parent
    traj_path = test_dir.parent / "data" / "gc_3_stops.csv"
    df = loader.from_file(traj_path, timestamp='unix_timestamp', datetime='local_timestamp', user_id='identifier')
    return df

@pytest.fixture(scope="module")
def base_df():
    test_dir = Path(__file__).resolve().parent
    data_path = test_dir.parent / "data" / "gc_sample.csv"
    df = pd.read_csv(data_path)

    # create tz_offset column
    df['tz_offset'] = -3600
    df.loc[df.index[:5000],'tz_offset'] = -7200
    df.loc[df.index[-5000:], 'tz_offset'] = 3600

    # create string datetime column
    df['local_datetime'] = loader._unix_offset_to_str(df.timestamp, df.tz_offset)
    
    # create x, y columns in web mercator
    gdf = gpd.GeoSeries(gpd.points_from_xy(df.longitude, df.latitude),
                            crs="EPSG:4326")
    projected = gdf.to_crs("EPSG:3857")
    df['x'] = projected.x
    df['y'] = projected.y
    
    df['geohash'] = df.apply(lambda x: gh.encode(x.latitude, x.longitude, precision=7), axis=1)
    # col names:  ['uid', 'timestamp', 'latitude', 'longitude', 'tz_offset', 'local_datetime', 'x', 'y', 'geohash'
    # dtypes: [object, int64, float64, float64, int64, object, float64, float64, object]
    return df


@pytest.fixture(scope="module")
def per_user_test_data(base_df):
    traj_cols = {
        "user_id": "uid",
        "timestamp": "timestamp",
        "x": "x",
        "y": "y",
    }
    local_dates = loader.naive_datetime_from_unix_and_offset(
        base_df[traj_cols["timestamp"]], base_df["tz_offset"]
    ).dt.date
    selected_users = base_df[traj_cols["user_id"]].drop_duplicates().iloc[1:4]
    sample_df = base_df[
        base_df[traj_cols["user_id"]].isin(selected_users)
        & (local_dates == local_dates.min())
    ]
    data = loader.from_df(sample_df, traj_cols=traj_cols, parse_dates=True, mixed_timezone_behavior="utc")
    return data, traj_cols

@pytest.fixture(scope="module")
def single_user_df(base_df):
    uid = base_df.uid.drop_duplicates().iloc[5]
    return base_df[base_df.uid == uid].drop(columns=['uid'])

@pytest.fixture
def column_variations():
    return {
        # 0->timestamp, 1->latitude, 2->longitude, 3->tz_offset, 4->local_datetime, 5->x, 6->y, 7->geohash
        "default-timestamp-xy": ([0, 5, 6], ["timestamp", "x", "y"], ["timestamp", "x", "y"]),
        "alt-timestamp-xy": ([0, 5, 6], ["unix_time", "merc_x", "merc_y"], ["timestamp", "x", "y"]),
        # note we want [longitude, latitude] for latlon
        "default-datetime-latlon": ([4, 2, 1], ["local_datetime", "longitude", "latitude"], ["datetime", "longitude", "latitude"]),
        "alt-datetime-latlon": ([4, 2, 1], ["event_time", "lon", "lat"], ["datetime", "longitude", "latitude"]),
        "explicit-start-datetime": ([4, 2, 1], ["start_dt_col", "lon", "lat"], ["start_datetime", "longitude", "latitude"])
    }


@pytest.fixture
def simple_traj_ts(simple_traj):
    df = simple_traj.copy()
    df["timestamp"] = filters.to_timestamp(df["datetime"])
    df["location_id"] = [0, 0, 0, 0, 0, 0, 1]
    return df


@pytest.fixture
def two_stop_traj():
    """Trajectory with two clear stops separated by a long gap."""
    np.random.seed(0)
    base = 1609459200  # 2021-01-01 00:00:00 UTC
    rows = []
    for i in range(20):
        rows.append({'x': np.random.normal(0, 2), 'y': np.random.normal(0, 2),
                     'timestamp': base + i * 30})
    t = base + 20 * 30 + 1800
    for i in range(20):
        rows.append({'x': np.random.normal(1000, 2), 'y': np.random.normal(1000, 2),
                     'timestamp': t + i * 30})
    return pd.DataFrame(rows)


@pytest.fixture
def hdbscan_traj(two_stop_traj):
    return two_stop_traj


def _assert_single_stop_plus_noise(labels):
    stop_labels = labels.iloc[:6]
    assert (stop_labels >= 0).all()
    assert stop_labels.nunique() == 1
    assert labels.iloc[6] == -1


def _assert_two_stops(labels):
    first_stop = labels.iloc[:20]
    second_stop = labels.iloc[20:]
    assert (first_stop >= 0).all()
    assert (second_stop >= 0).all()
    assert first_stop.nunique() == 1
    assert second_stop.nunique() == 1
    assert first_stop.iloc[0] != second_stop.iloc[0]
    assert labels[labels >= 0].nunique() == 2

## ============================================= TESTS =========================================
@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("sequential", id="sequential"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("soc", id="soc"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("infostop", id="infostop"),
    ],
)
@pytest.mark.parametrize(
    "input_case",
    [
        pytest.param("xy-timestamp", id="xy-timestamp"),
        pytest.param("latlon-timestamp", id="latlon-timestamp"),
        pytest.param("xy-datetime", id="xy-datetime"),
        pytest.param("latlon-datetime", id="latlon-datetime"),
    ],
)
def test_stop_output_is_valid_stop_df(base_df, stop_df_schema_case_registry, stop_df_schema_input_case_registry, algo_name, input_case):
    case = stop_df_schema_case_registry[algo_name]
    input_cfg = stop_df_schema_input_case_registry[input_case]

    first_user = base_df["uid"].iloc[0]
    single_user = base_df[base_df["uid"] == first_user].head(1500)
    input_df = single_user[input_cfg["cols"]].copy()

    if "datetime" in input_cfg["traj_cols"]:
        dt_col = input_cfg["traj_cols"]["datetime"]
        input_df[dt_col] = pd.to_datetime(input_df[dt_col], utc=True)

    stops_df = case["fn"](
        data=input_df,
        traj_cols=input_cfg["traj_cols"],
        complete_output=False,
        **case["kwargs"],
    )

    assert loader._is_stop_df(stops_df, traj_cols=input_cfg["traj_cols"], parse_dates=False)


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("infostop", id="infostop"),
    ],
)
def test_coordinate_label_algorithms_single_stop_fixture(
    simple_traj_ts,
    coordinate_label_case_registry,
    algo_name,
):
    case = coordinate_label_case_registry[algo_name]
    labels = case["fn"](
        simple_traj_ts,
        traj_cols={"timestamp": "timestamp", "x": "x", "y": "y"},
        **case["single_kwargs"],
    )

    _assert_single_stop_plus_noise(labels)


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("soc", id="soc"),
        pytest.param("infostop", id="infostop"),
    ],
)
def test_coordinate_label_algorithms_two_stop_fixture(
    two_stop_traj,
    coordinate_label_case_registry,
    algo_name,
):
    case = coordinate_label_case_registry[algo_name]
    labels = case["fn"](
        two_stop_traj,
        traj_cols={"timestamp": "timestamp", "x": "x", "y": "y"},
        **case["two_stop_kwargs"],
    )

    _assert_two_stops(labels)


def test_hdbscan_respects_explicit_xy_column_names(two_stop_traj):
    traj = two_stop_traj.rename(
        columns={"timestamp": "unix_time", "x": "merc_x", "y": "merc_y"}
    )
    labels = hdbscan_labels(
        traj,
        time_thresh=5,
        min_pts=3,
        min_cluster_size=3,
        dur_min=5,
        traj_cols={"timestamp": "unix_time", "x": "merc_x", "y": "merc_y"},
    )

    _assert_two_stops(labels)

   
##########################################
####          LACHESIS TESTS          #### 
##########################################
@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("lachesis", id="lachesis"),
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
    ],
)
def test_labels_single_stop_shared(simple_traj, stop_test_params, shared_algo_registry, algo_name):
    case = shared_algo_registry[algo_name]
    labels = case["label_fn"](
        data=simple_traj,
        traj_cols={"x": "x", "y": "y", "datetime": "datetime"},
        dt_max=stop_test_params["dt_max"],
        delta_roam=stop_test_params["delta_roam"],
        dur_min=5,
        **case["extra_kwargs"],
    )

    assert list(labels.values) == [0, 0, 0, 0, 0, 0, -1]


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("lachesis", id="lachesis"),
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
    ],
)
def test_labels_too_sparse_shared(simple_traj, stop_test_params, shared_algo_registry, algo_name):
    case = shared_algo_registry[algo_name]
    labels = case["label_fn"](
        simple_traj,
        traj_cols={"x": "x", "y": "y", "datetime": "datetime"},
        dt_max=stop_test_params["dt_max"],
        delta_roam=stop_test_params["bad_delta_roam"],
        dur_min=1,
        **case["extra_kwargs"],
    )
    assert all(labels == -1)


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("lachesis", id="lachesis"),
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
    ],
)
def test_labels_insufficient_duration_shared(simple_traj, stop_test_params, shared_algo_registry, algo_name):
    case = shared_algo_registry[algo_name]
    labels = case["label_fn"](
        simple_traj,
        traj_cols={"x": "x", "y": "y", "datetime": "datetime"},
        dt_max=stop_test_params["dt_max"],
        delta_roam=stop_test_params["delta_roam"],
        dur_min=10,
        **case["extra_kwargs"],
    )
    assert all(labels == -1)


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("lachesis", id="lachesis"),
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("sequential-centroid", id="sequential-centroid"),
        pytest.param("sequential-medoid", id="sequential-medoid"),
    ],
)
def test_number_labels_matches_stop_count_shared(single_user_df, shared_algo_registry, algo_name):
    traj_cols = {
        "timestamp": "timestamp",
        "x": "x", "y": "y"
    }
    case = shared_algo_registry[algo_name]

    data = loader.from_df(single_user_df, traj_cols=traj_cols, parse_dates=True, mixed_timezone_behavior="utc")
    stops_df = case["stop_fn"](
        data=data,
        traj_cols=traj_cols,
        dur_min=5,
        dt_max=60,
        delta_roam=100,
        complete_output=False,
        keep_col_names=False,
        **case["extra_kwargs"],
    )
    labels = case["label_fn"](
        data=data,
        traj_cols=traj_cols,
        dur_min=5,
        dt_max=60,
        delta_roam=100,
        **case["extra_kwargs"],
    )
    labels = labels[labels != -1]

    assert len(stops_df) == labels.nunique()



# Test to check if they identify correct number of stops
def test_lachesis_ground_truth(agent_traj_ground_truth):
    traj_cols = {'user_id':'identifier',
             'x':'x',
             'y':'y',
             'timestamp':'unix_timestamp'}
    lachesis_out = lachesis_labels(
        agent_traj_ground_truth, delta_roam=60, dur_min=3, dt_max=45, traj_cols=traj_cols
    )

    num_clusters = sum(lachesis_out.unique() > -1)
    assert num_clusters == 3


def test_seqscan_labels_filters_on_mapped_user_column():
    data = pd.DataFrame(
        {
            "uid": ["a"] * 3 + ["b"] * 3,
            "timestamp": [0, 60, 120, 0, 60, 120],
            "x": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            "y": [0.0] * 6,
        }
    )

    labels = seqscan_labels(
        data,
        dist_thresh=1,
        min_pts=2,
        time_thresh=5,
        dur_min=0,
        user_id="a",
        traj_cols={"user_id": "uid", "timestamp": "timestamp", "x": "x", "y": "y"},
    )

    assert labels.index.tolist() == [0, 1, 2]
    assert labels.tolist() == [0, 0, 0]


def test_lachesis_measures_lon_lat_distances_in_meters():
    # 0.0007 degrees of longitude at 60N is about 39 m, within delta_roam.
    data = pd.DataFrame({
        "longitude": np.tile([0., 0.0007], 5),
        "latitude": 60.,
        "timestamp": np.arange(10) * 180,
    })
    assert lachesis_labels(data, dt_max=60, delta_roam=50).tolist() == [0] * 10


@pytest.mark.parametrize("method", ["sliding", "centroid", "medoid"])
def test_detect_stops_measures_lon_lat_distances_in_meters(method):
    # Alternating pings 39 m apart form a stop; 1 km apart they do not.
    near, far = [pd.DataFrame({
        "longitude": np.tile([0., step], 5),
        "latitude": 60.,
        "timestamp": np.arange(10) * 180,
    }) for step in (0.0007, 0.018)]
    kwargs = dict(delta_roam=50, dt_max=60, dur_min=5, method=method)
    assert detect_stops_labels(near, **kwargs).tolist() == [0] * 10
    assert detect_stops_labels(far, **kwargs).tolist() == [-1] * 10


def test_lachesis_accepts_gap_equal_to_dt_max():
    data = pd.DataFrame(
        {
            "timestamp": [0, 300, 600],
            "x": [0.0, 0.0, 0.0],
            "y": [0.0, 0.0, 0.0],
        }
    )

    labels = lachesis_labels(data, dt_max=5, delta_roam=1, dur_min=10)

    assert labels.tolist() == [0, 0, 0]


def test_lachesis_does_not_recheck_initial_window_endpoint(monkeypatch):
    data = pd.DataFrame(
        {
            "timestamp": [0, 300, 600],
            "x": [0.0, 0.1, 0.2],
            "y": [0.0, 0.0, 0.0],
        }
    )
    calls = []
    original = utils._update_diameter

    def record_update(point, previous, diameter, metric):
        calls.append(point.copy())
        return original(point, previous, diameter, metric)

    monkeypatch.setattr(utils, "_update_diameter", record_update)
    lachesis_labels(data, dt_max=5, delta_roam=1, dur_min=5)

    assert len(calls) == 1
    assert calls[0].tolist() == [0.2, 0.0]

def test_soc_stationary_then_move():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180, 240, 300],
            "x": [0.0, 0.0, 0.0, 0.0, 100.0, 200.0],
            "y": [0.0] * 6,
        }
    )

    labels = soc_labels(data, delta_roam=1, dur_min=2)

    assert labels.tolist() == [0, 0, 0, 0, -1, -1]


def test_soc_look_back_controls_core_labeling():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180, 240, 300],
            "x": [0.0, 0.6, 1.2, 1.8, 2.4, 10.0],
            "y": [0.0] * 6,
        }
    )

    # A slow drift: each forward Eps-sequence holds only the next ping, so
    # pings 1 to 3 are core only through the ping behind them.
    assert soc_labels(data, delta_roam=1, dur_min=2).tolist() == [-1, 0, 0, 0, 0, -1]
    assert soc_labels(data, delta_roam=1, dur_min=2, look_back=False).tolist() == [-1] * 6
    assert soc(data, delta_roam=1, dur_min=2)['duration'].tolist() == [3]


def test_soc_reachability_uses_any_covering_core():
    data = pd.DataFrame(
        {
            "timestamp": np.arange(16) * 60,
            "x": [0.0] * 5 + [0.9] * 5 + [-0.5] + [0.0] * 5,
            "y": [0.0] * 16,
        }
    )

    # Ping 10 leaves the circle of the latest core ping (x=0.9) but stays in
    # the circle of the earlier core pings (x=0).
    assert soc_labels(data, delta_roam=1, dur_min=3).tolist() == [0] * 16


def test_soc_reach_back_links_cores_through_backward_sequences():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180, 200, 320, 420],
            "x": [0.0, 0.0, 0.9, -0.5, -1.3, -2.0, 10.0],
            "y": [0.0] * 7,
        }
    )

    # Ping 3 ends the forward Eps-sequence of core ping 0 and lies in the
    # backward Eps-sequence of core ping 4.
    assert soc_labels(data, delta_roam=1, dur_min=2).tolist() == [0, 0, 0, 0, 1, 1, -1]
    assert soc_labels(data, delta_roam=1, dur_min=2, reach_back=True).tolist() == [0, 0, 0, 0, 0, 0, -1]
    assert len(soc(data, delta_roam=1, dur_min=2, reach_back=True)) == 1


def test_soc_isolated_pings_are_not_core_despite_long_gaps():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 1260, 1320],
            "x": [0.0, 10.0, 20.0, 30.0],
            "y": [0.0] * 4,
        }
    )

    labels = soc_labels(data, delta_roam=1, dur_min=10)

    assert labels.tolist() == [-1, -1, -1, -1]


def test_soc_keeps_trailing_reachable_pings():
    data = pd.DataFrame(
        {
            "timestamp": [0, 100, 130, 160, 190],
            "x": [-0.8, 0.0, 0.0, 0.9, 5.0],
            "y": [0.0] * 5,
        }
    )

    labels = soc_labels(data, delta_roam=1, dur_min=2)

    assert labels.tolist() == [0, 0, 0, 0, -1]


def test_soc_reachability_uses_immediately_preceding_core():
    data = pd.DataFrame(
        {
            # The second stop needs 120 seconds between its observed endpoints.
            "timestamp": [0, 60, 120, 180, 200, 320, 420],
            "x": [0.0, 0.0, 0.9, -0.5, -1.3, -2.0, 10.0],
            "y": [0.0] * 7,
        }
    )

    labels = soc_labels(data, delta_roam=1, dur_min=2)

    assert labels.tolist() == [0, 0, 0, 0, 1, 1, -1]


def test_soc_adjacent_core_pings_outside_circle_split_stops():
    data = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180, 240, 300],
            "x": [0.0, 0.0, 0.0, 100.0, 100.0, 100.0],
            "y": [0.0] * 6,
        }
    )

    labels = soc_labels(data, delta_roam=1, dur_min=2)

    assert labels.tolist() == [0, 0, 0, 1, 1, 1]


def test_soc_return_anchors_uses_active_core_ping():
    data = pd.DataFrame(
        {
            # The later core sequence spans exactly 120 seconds (120 to 240).
            "timestamp": [0, 100, 110, 120, 240, 340],
            "x": [-0.5, 0.0, 0.9, -0.5, -0.5, 10.0],
            "y": [0.0] * 6,
        }
    )

    output = soc_labels(data, delta_roam=1, dur_min=2, return_anchors=True)

    assert output["cluster"].tolist() == [-1, 0, 0, 0, 0, -1]
    assert output["anchor_time"].tolist() == [pd.NA, 100, 100, 120, 240, pd.NA]


def test_soc_return_anchors_empty_schema():
    data = pd.DataFrame({"timestamp": [0], "x": [0.0], "y": [0.0]}).iloc[:0]

    output = soc_labels(data, delta_roam=1, return_anchors=True)

    assert list(output.columns) == ["cluster", "anchor_time"]
    assert output.empty


@pytest.mark.parametrize("t_key", ["timestamp", "datetime"])
def test_soc_overlapping_containment_areas(t_key):
    # At 300 the ping leaves the newer circle at x=80 but is still
    # inside the earlier circle at x=0.
    times = pd.Series([0, 60, 120, 180, 240, 300], dtype="Int64")
    if t_key == "datetime":
        times = pd.to_datetime(times, unit="s", utc=True)
    data = pd.DataFrame({t_key: times, "x": [0., 0., 80., 80., 80., -50.], "y": 0.})
    data.index = [2, 4, 6, 8, 10, 12]
    result = soc_labels(data, delta_roam=100, dur_min=2, return_anchors=True)

    assert result.index.equals(data.index)
    assert result["cluster"].tolist() == [0] * 6
    assert result["anchor_time"].dtype == times.dtype
    assert result["anchor_time"].tolist() == times.iloc[[0, 1, 2, 3, 4, 4]].tolist()


def test_soc_gap_ends_all_containment_areas():
    data = pd.DataFrame({"timestamp": [0, 300, 1800, 2100], "x": 0., "y": 0.})
    for algorithm in (soc_labels, soc_vectorized_labels):
        assert algorithm(data, 100, dt_max=15, reach_back=True).tolist() == [0, 0, 1, 1]
        assert algorithm(data, 100, dt_max=np.inf).tolist() == [0, 0, 0, 0]
    assert soc_labels(data, 100).tolist() == [0, 0, 0, 0]
    assert soc(data, 100)['duration'].tolist() == [35]


def test_soc_dbscan_merges_consecutive_stops():
    data = pd.DataFrame({
        'timestamp': [0, 300, 600, 900, 1200],
        'x': [0., 0., 100., 9., 9.],
        'y': 0.,
    })
    options = dict(delta_roam=5, postprocessing='dbscan', eps=10)

    assert soc_labels(data, delta_roam=5).tolist() == [0, 0, -1, 1, 1]
    assert soc_labels(data, **options).tolist() == [0, 0, -1, 0, 0]
    assert soc_labels(data, delta_roam=5, postprocessing='dbscan', eps=8).tolist() == [0, 0, -1, 1, 1]
    assert soc_labels(data, min_pts=3, **options).tolist() == [0, 0, -1, 1, 1]
    assert soc_labels(data, dt_max=5, **options).tolist() == [0, 0, -1, 1, 1]

    stops = soc(data, **options)
    assert stops['x'].tolist() == [4.5]
    assert stops['duration'].tolist() == [20]


@pytest.mark.parametrize("labels_per_user, stops_per_user", [
    (soc_labels_per_user, soc_per_user),
    (lachesis_labels_per_user, lachesis_per_user),
])
def test_dbscan_postprocessing_per_user(labels_per_user, stops_per_user):
    data = pd.DataFrame({
        'user_id': ['a'] * 4 + ['b'] * 4,
        'timestamp': [0, 300, 600, 900] * 2,
        'x': [0., 0., 9., 9., 0., 0., 18., 18.],
        'y': 0.,
    })
    options = dict(delta_roam=5, postprocessing='dbscan', eps=10)
    labels = labels_per_user(data, **options)
    assert labels.tolist() == [0] * 6 + [1, 1]
    stops = stops_per_user(data, **options)
    assert stops['user_id'].tolist() == ['a', 'b', 'b']
    assert stops['cluster'].tolist() == [0, 0, 1]
    assert labels_per_user(data, min_pts=3, **options).tolist() == [0, 0, 1, 1] * 2
    assert stops_per_user(data, min_pts=3, **options)['cluster'].tolist() == [0, 1] * 2


@pytest.mark.parametrize("algorithm", [lachesis_labels, soc_labels])
def test_dbscan_postprocessing_requires_eps_and_min_pts(algorithm):
    data = pd.DataFrame({'timestamp': [0, 300], 'x': 0., 'y': 0.})
    with pytest.raises(ValueError, match='eps is required'):
        algorithm(data, delta_roam=5, postprocessing='dbscan')
    with pytest.raises(ValueError, match='min_pts is required'):
        algorithm(data, delta_roam=5, postprocessing='dbscan', eps=10, min_pts=None)


##########################################
####        SEQUENTIAL TESTS          #### 
##########################################

def test_sequential_ground_truth(agent_traj_ground_truth):
    """Test sequential detection on ground truth data."""
    traj_cols = {'user_id':'identifier',
             'x':'x',
             'y':'y',
             'timestamp':'unix_timestamp'}
    
    sequential_out = detect_stops_labels(
        agent_traj_ground_truth,
        delta_roam=45,
        dt_max=60,
        dur_min=3,
        method='sliding',
        traj_cols=traj_cols
    )

    num_clusters = sum(sequential_out.unique() > -1)
    assert 2 <= num_clusters <= 5, f"Expected 2-5 stops, got {num_clusters}"

def test_sequential_noise_tolerance_disabled():
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 1200],
        "x": [0.0, 0.0, 120.0, 0.0, 0.0],
        "y": [0.0] * 5,
    })

    labels = detect_stops_labels(
        data, delta_roam=100, dt_max=15, dur_min=5,
        max_distance_threshold=None,
    )

    assert labels.tolist() == [0, 0, -1, 1, 1]

def test_sequential_noise_tolerance_multiple_pings():
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 1200],
        "x": [0.0, 0.0, 120.0, 130.0, 0.0],
        "y": [0.0] * 5,
    })

    labels = detect_stops_labels(
        data, delta_roam=100, dt_max=15, dur_min=5,
        max_distance_threshold=150,
    )

    assert labels.tolist() == [0, 0, -1, -1, 0]

def test_sequential_noise_tolerance_prevents_drift():
    # Each step is within 150, but 240 is outside the anchor's tolerance.
    # The two outliers are also too far apart to form their own stop.
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 1200, 1500],
        "x": [0.0, 0.0, 120.0, 240.0, 0.0, 0.0],
        "y": [0.0] * 6,
    })

    labels = detect_stops_labels(
        data, delta_roam=100, dt_max=15, dur_min=5,
        max_distance_threshold=150,
    )

    assert labels.tolist() == [0, 0, -1, -1, 1, 1]


@pytest.mark.parametrize("method", ["sliding", "centroid"])
def test_sequential_noise_tolerance_uses_anchor(method):
    # 200 is near the last member (80), but beyond both anchors (0 and 40).
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 1200],
        "x": [0.0, 80.0, 200.0, 0.0, 0.0],
        "y": [0.0] * 5,
    })
    labels = detect_stops_labels(
        data, method=method, delta_roam=100, max_distance_threshold=150,
    )
    assert labels.tolist() == [0, 0, -1, 1, 1]


@pytest.mark.parametrize("departure", [[], [400.0]])
def test_sequential_noise_tolerance_preserves_nearby_stop(departure):
    x = [0.0, 0.0, 120.0, 120.0] + departure
    data = pd.DataFrame({
        "timestamp": np.arange(len(x)) * 300,
        "x": x,
        "y": 0.0,
    })
    labels = detect_stops_labels(data, delta_roam=100, max_distance_threshold=150)
    assert labels.tolist() == [0, 0, 1, 1] + [-1] * len(departure)


def test_sequential_noise_tolerance_uses_running_centroid():
    # 180 is within 150 of the centroid (40), but not the first point.
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900],
        "x": [0.0, 80.0, 180.0, 0.0],
        "y": [0.0] * 4,
    })
    labels = detect_stops_labels(
        data, method="centroid", delta_roam=100, max_distance_threshold=150,
    )
    assert labels.tolist() == [0, 0, -1, 0]


def test_sequential_noise_tolerance_reconsiders_outliers_after_gap():
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 2100],
        "x": [0.0, 0.0, 120.0, 140.0, 0.0],
        "y": [0.0] * 5,
    })
    labels = detect_stops_labels(data, dt_max=15, max_distance_threshold=150)
    assert labels.tolist() == [0, 0, 1, 1, -1]


def test_sequential_noise_tolerance_centroid_count_after_skip():
    # After skipping 120, the mean of 0 and 90 is 45, so 140 is in range.
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900],
        "x": [0.0, 120.0, 90.0, 140.0],
        "y": 0.0,
    })
    labels = detect_stops_labels(data, method="centroid", max_distance_threshold=150)
    assert labels.tolist() == [0, -1, 0, 0]


def test_sequential_noise_tolerance_retries_short_candidate():
    data = pd.DataFrame({
        "timestamp": [0, 60, 240, 360],
        "x": [0.0, 80.0, 160.0, 160.0],
        "y": 0.0,
    })
    labels = detect_stops_labels(data, max_distance_threshold=150)
    assert labels.tolist() == [-1, 0, 0, 0]


def test_sequential_noise_tolerance_retries_skipped_ping():
    # The first candidate is too short. Its skipped ping starts a valid stop.
    data = pd.DataFrame({
        "timestamp": [0, 60, 120, 240, 360],
        "x": [0.0, 120.0, 0.0, 200.0, 120.0],
        "y": 0.0,
    })
    labels = detect_stops_labels(data, max_distance_threshold=150)
    assert labels.tolist() == [-1, 0, -1, 0, 0]


def test_sequential_noise_tolerance_duration():
    data = pd.DataFrame({
        "timestamp": [0, 60, 300, 540],
        "x": [0.0, 0.0, 120.0, 130.0],
        "y": [0.0] * 4,
    })

    labels = detect_stops_labels(
        data, delta_roam=100, dt_max=15, dur_min=5,
        max_distance_threshold=150,
    )

    assert labels.tolist() == [-1, -1, -1, -1]

def test_sequential_noise_tolerance_centroid():
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900],
        "x": [0.0, 0.0, 120.0, -90.0],
        "y": [0.0] * 4,
    })

    labels = detect_stops_labels(
        data, delta_roam=100, dt_max=15, dur_min=5,
        method="centroid",
        max_distance_threshold=150,
    )

    assert labels.tolist() == [0, 0, -1, 0]

def test_sequential_noise_tolerance_stop_summary():
    data = pd.DataFrame({
        "timestamp": [0, 300, 600, 900, 1200],
        "x": [0.0, 0.0, 120.0, 130.0, 0.0],
        "y": [0.0] * 5,
    })

    stops = detect_stops(
        data,
        delta_roam=100,
        dt_max=15,
        dur_min=5,
        max_distance_threshold=150,
        complete_output=True,
    )

    assert len(stops) == 1
    assert stops["n_pings"].iloc[0] == 3
    assert stops["duration"].iloc[0] == 20
    assert stops["x"].iloc[0] == 0.0

@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("soc", id="soc"),
        pytest.param("sequential", id="sequential"),
        pytest.param("infostop", id="infostop"),
    ],
)
@pytest.mark.parametrize(
    "n_jobs",
    [
        pytest.param(1, id="n_jobs_1"),
        pytest.param(2, id="n_jobs_2"),
    ],
)
def test_per_user_wrapper_outputs_valid_stop_df(per_user_test_data, per_user_wrapper_case_registry, algo_name, n_jobs):
    df, traj_cols = per_user_test_data
    case = per_user_wrapper_case_registry[algo_name]

    stops_df = case["stop_fn"](
        data=df,
        traj_cols=traj_cols,
        n_jobs=n_jobs,
        **case["kwargs"],
    )

    assert not stops_df.empty
    assert loader._is_stop_df(stops_df, traj_cols=traj_cols, parse_dates=False)
    assert traj_cols["user_id"] in stops_df.columns
    assert stops_df[traj_cols["user_id"]].nunique() > 1


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("soc", id="soc"),
        pytest.param("sequential", id="sequential"),
        pytest.param("infostop", id="infostop"),
    ],
)
@pytest.mark.parametrize(
    "n_jobs",
    [
        pytest.param(1, id="n_jobs_1"),
        pytest.param(2, id="n_jobs_2"),
    ],
)
def test_per_user_label_wrapper_matches_single_user_reference(per_user_test_data, per_user_wrapper_case_registry, algo_name, n_jobs):
    df, traj_cols = per_user_test_data
    case = per_user_wrapper_case_registry[algo_name]

    labels = case["label_fn"](
        data=df,
        traj_cols=traj_cols,
        n_jobs=n_jobs,
        **case["kwargs"],
    )

    uid = traj_cols["user_id"]
    ts = traj_cols["timestamp"]

    expected_labels = pd.Series(index=df.index, dtype=labels.dtype)
    for _, group in df.groupby(uid, sort=False):
        expected_labels.loc[group.index] = case["single_user_label_fn"](
            data=group,
            traj_cols=traj_cols,
            **case["kwargs"],
        ).values

    computed = pd.DataFrame({
        uid: df[uid].values,
        ts: df[ts].values,
        "label": labels.values,
    })
    expected = pd.DataFrame({
        uid: df[uid].values,
        ts: df[ts].values,
        "label": expected_labels.values,
    })

    key_cols = [uid, ts]
    assert not computed.duplicated(key_cols).any()
    assert not expected.duplicated(key_cols).any()

    merged = computed.merge(
        expected,
        on=key_cols,
        how="inner",
        validate="one_to_one",
        suffixes=("_computed", "_expected"),
    )

    assert len(labels) == len(df)
    assert labels.index.equals(df.index)
    assert len(merged) == len(df)
    assert (merged["label_computed"] == merged["label_expected"]).all()

def test_sequential_temporal_gap_breaks_stop(simple_traj, stop_test_params):
    """Test that temporal gap larger than dt_max breaks a stop."""
    # simple_traj has a gap of stop_test_params['gap_minutes'] between ping 6 and 7.
    labels = detect_stops_labels(
        data=simple_traj,
        dt_max=stop_test_params["dt_max"],
        delta_roam=stop_test_params["delta_roam"],
        dur_min=5,  # Need 5 min duration
        method='sliding',
        traj_cols={"x":"x","y":"y","datetime":"datetime"}
    )
    
    # First 6 points form a stop, last point is noise
    assert list(labels.values) == [0,0,0,0,0,0,-1]

@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("sequential", id="sequential"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("soc", id="soc"),
        pytest.param("infostop", id="infostop"),
    ],
)
def test_stop_detection_latlon_vs_xy_consistency(base_df, latlon_xy_consistency_case_registry, algo_name):
    """Test that algorithms run with both lat/lon and x/y coordinates without errors."""
    # Get single user data
    first_user = base_df['uid'].iloc[0]
    single_user = base_df[base_df['uid'] == first_user].head(1500)
    case = latlon_xy_consistency_case_registry[algo_name]
    
    # Test with lat/lon
    df_latlon = loader.from_df(
        single_user[['timestamp', 'latitude', 'longitude']],
        traj_cols={'timestamp': 'timestamp', 'latitude': 'latitude', 'longitude': 'longitude'},
        parse_dates=True,
        mixed_timezone_behavior="utc"
    )
    
    stops_latlon = case["fn"](
        data=df_latlon,
        traj_cols={'timestamp': 'timestamp', 'latitude': 'latitude', 'longitude': 'longitude'},
        **case["kwargs"],
    )
    
    # Test with x/y (note: delta_roam needs adjustment for different units)
    df_xy = loader.from_df(
        single_user[['timestamp', 'x', 'y']],
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'},
        parse_dates=True,
        mixed_timezone_behavior="utc"
    )
    
    stops_xy = case["fn"](
        data=df_xy,
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'},
        **case["kwargs"],
    )
    
    # Main test is that both run without error.
    assert isinstance(stops_latlon, pd.DataFrame)
    assert isinstance(stops_xy, pd.DataFrame)


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("tadbscan-labels", id="tadbscan-labels"),
        pytest.param("dbstop-labels", id="dbstop-labels"),
        pytest.param("seqscan-labels", id="seqscan-labels"),
        pytest.param("hdbscan-labels", id="hdbscan-labels"),
    ],
)
def test_density_label_algorithms_latlon_vs_xy_consistency(base_df, latlon_xy_label_consistency_case_registry, algo_name):
    first_user = base_df['uid'].iloc[0]
    single_user = base_df[base_df['uid'] == first_user].head(1500)
    case = latlon_xy_label_consistency_case_registry[algo_name]

    labels_latlon = case["fn"](
        single_user[['timestamp', 'latitude', 'longitude']],
        traj_cols={'timestamp': 'timestamp', 'latitude': 'latitude', 'longitude': 'longitude'},
        **case["kwargs"],
    )
    labels_xy = case["fn"](
        single_user[['timestamp', 'x', 'y']],
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'},
        **case["kwargs"],
    )

    assert len(labels_latlon) == len(single_user)
    assert len(labels_xy) == len(single_user)


@pytest.mark.parametrize(
    "algo_name,return_cores",
    [
        pytest.param("dbstop", False, id="dbstop-series"),
        pytest.param("dbstop", True, id="dbstop-cores"),
        pytest.param("tadbscan", False, id="tadbscan-series"),
        pytest.param("tadbscan", True, id="tadbscan-cores"),
        pytest.param("seqscan", False, id="seqscan-series"),
        pytest.param("seqscan", True, id="seqscan-cores"),
        pytest.param("lachesis", False, id="lachesis-series"),
        pytest.param("soc", False, id="soc-series"),
        pytest.param("sequential", False, id="sequential-series"),
        pytest.param("hdbscan", False, id="hdbscan-series"),
        pytest.param("hdbscan", True, id="hdbscan-cores"),
        pytest.param("grid-based", False, id="grid-based-series"),
        pytest.param("infostop", False, id="infostop-series"),
    ],
)
def test_label_concat_with_empty_input_preserves_schema(
    simple_traj_ts,
    label_concat_case_registry,
    algo_name,
    return_cores,
):
    case = label_concat_case_registry[algo_name]
    if return_cores and not case["supports_return_cores"]:
        pytest.skip("Algorithm does not expose return_cores.")

    non_empty = simple_traj_ts
    empty = non_empty.iloc[:0]

    kwargs = dict(case["kwargs"])
    if case["supports_return_cores"]:
        kwargs["return_cores"] = return_cores

    labels_non_empty = case["fn"](non_empty, traj_cols=case["traj_cols"], **kwargs)
    labels_empty = case["fn"](empty, traj_cols=case["traj_cols"], **kwargs)

    concatenated = pd.concat([labels_empty, labels_non_empty])

    assert len(concatenated) == len(labels_non_empty)
    assert concatenated.index.equals(labels_non_empty.index)

    if return_cores:
        assert isinstance(labels_empty, pd.DataFrame)
        assert isinstance(concatenated, pd.DataFrame)
        assert list(labels_empty.columns) == list(labels_non_empty.columns)
        assert list(concatenated.columns) == ["cluster", "core", "promotion_time"]
        assert is_integer_dtype(concatenated["cluster"].dtype)
        assert is_integer_dtype(concatenated["core"].dtype)
        assert concatenated.dtypes.equals(labels_non_empty.dtypes)
    else:
        assert isinstance(labels_empty, pd.Series)
        assert labels_empty.name == "cluster"
        assert isinstance(concatenated, pd.Series)
        assert concatenated.name == "cluster"
        assert is_integer_dtype(concatenated.dtype)
        assert concatenated.dtype == labels_non_empty.dtype


@pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
@pytest.mark.parametrize(
    "stop_detection_alg,kwargs",
    [
        pytest.param(
            dbstop_labels,
            {"dist_thresh": 25, "min_pts": 2, "time_thresh": 60, "return_cores": True},
            id="dbstop",
        ),
        pytest.param(
            detect_stops_labels,
            {"delta_roam": 25, "dt_max": 60, "dur_min": 1},
            id="sequential",
        ),
    ],
)
def test_daily_buckets_with_empty_day_preserve_dtypes(stop_detection_alg, kwargs, tz):
    times = pd.to_datetime(
        [0, 60, 120, 3 * 86400, 3 * 86400 + 60, 3 * 86400 + 120], unit="s", utc=True
    ).tz_convert(tz)
    data = pd.DataFrame({"datetime": times, "x": np.zeros(len(times)), "y": np.zeros(len(times))})

    buckets = [group for _, group in data.groupby(pd.Grouper(key="datetime", freq="D"))]
    assert any(group.empty for group in buckets)

    combined = pd.concat(
        [stop_detection_alg(group, datetime="datetime", x="x", y="y", **kwargs) for group in buckets]
    )
    reference = stop_detection_alg(data, datetime="datetime", x="x", y="y", **kwargs)

    assert len(combined) == len(data)
    if isinstance(combined, pd.DataFrame):
        assert combined.dtypes.equals(reference.dtypes)
    else:
        assert combined.dtype == reference.dtype


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param(
            "hdbscan",
            marks=pytest.mark.xfail(
                reason="Known overlap issue in hdbscan output; pending dedicated branch merge.",
                strict=False,
            ),
            id="hdbscan",
        ),
    ],
)
def test_density_algorithms_output_non_overlapping_stops(agent_traj_ground_truth, overlap_stop_case_registry, algo_name):
    case = overlap_stop_case_registry[algo_name]
    stops = case["fn"](agent_traj_ground_truth, traj_cols=case["traj_cols"], **case["kwargs"])

    assert isinstance(stops, pd.DataFrame)
    assert not has_overlapping_stops(stops, traj_cols=case["traj_cols"])


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("lachesis", id="lachesis"),
        pytest.param("sequential-sliding", id="sequential-sliding"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("tadbscan", id="tadbscan"),
    ],
)
def test_default_time_fallback_prefers_datetime(simple_traj_ts, stop_test_params, shared_algo_registry, fallback_label_case_registry, algo_name):
    """When both datetime and timestamp exist, default fallback should prioritize datetime."""
    traj = simple_traj_ts.copy()
    traj["timestamp"] = pd.Series(
        [3600 * i for i in range(len(traj))],
        index=traj.index,
        dtype="Int64",
    )

    if algo_name in shared_algo_registry:
        case = shared_algo_registry[algo_name]
        labels = case["label_fn"](
            traj,
            dt_max=stop_test_params["dt_max"],
            delta_roam=stop_test_params["delta_roam"],
            dur_min=5,
            **case["extra_kwargs"],
        )
    else:
        case = fallback_label_case_registry[algo_name]
        labels = case["fn"](traj, **case["kwargs"])

    assert list(labels.values) == [0, 0, 0, 0, 0, 0, -1]


def test_find_neighbors_datetime_relabels_to_unix_seconds(simple_traj, stop_test_params):
    graph = _find_neighbors(
        data=simple_traj,
        time_thresh=stop_test_params["dt_max"],
        traj_cols={"x": "x", "y": "y", "datetime": "datetime"},
        dist_thresh=stop_test_params["dist_thresh"],
        weighted=False,
        use_datetime=True,
        use_lon_lat=False,
        return_trees=False,
        relabel_nodes=True,
    )

    expected_nodes = filters.to_timestamp(simple_traj["datetime"]).to_list()
    assert list(graph.nodes()) == expected_nodes


def test_find_neighbors_nullable_timestamp_relabels_to_unix_seconds(simple_traj, stop_test_params):
    traj = simple_traj.copy()
    traj["timestamp"] = filters.to_timestamp(traj["datetime"]).astype("Int64")

    graph = _find_neighbors(
        data=traj,
        time_thresh=stop_test_params["dt_max"],
        traj_cols={"x": "x", "y": "y", "timestamp": "timestamp"},
        dist_thresh=stop_test_params["dist_thresh"],
        weighted=False,
        use_datetime=False,
        use_lon_lat=False,
        return_trees=False,
        relabel_nodes=True,
    )

    expected_nodes = traj["timestamp"].astype("int64").to_list()
    assert list(graph.nodes()) == expected_nodes

##########################################
####      EMPTY DATAFRAME TESTS       #### 
##########################################

@pytest.fixture
def empty_traj():
    """Empty trajectory DataFrame with standard columns."""
    return pd.DataFrame(columns=[
        'timestamp', 'longitude', 'latitude', 'user_id', 'location_id'
    ])

@pytest.fixture
def empty_traj_xy():
    """Empty trajectory DataFrame with x,y coordinates."""
    return pd.DataFrame(columns=[
        'timestamp', 'x', 'y', 'user_id', 'location_id'
    ])


@pytest.fixture
def empty_complete_case_registry():
    return {
        "grid-based": {
            "fn": grid_based,
            "kwargs": {
                "time_thresh": 120,
                "min_cluster_size": 2,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                    'location_id': 'location_id'
                },
            },
            "expected_cols": {'timestamp', 'end_timestamp', 'n_pings', 'max_gap', 'duration', 'location_id'},
        },
        "sequential": {
            "fn": detect_stops,
            "kwargs": {
                "delta_roam": 100,
                "dt_max": 60,
                "dur_min": 5,
                "method": "sliding",
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "hdbscan": {
            "fn": st_hdbscan,
            "kwargs": {
                "time_thresh": 60,
                "min_pts": 2,
                "min_cluster_size": 2,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "lachesis": {
            "fn": lachesis,
            "kwargs": {
                "delta_roam": 100,
                "dt_max": 60,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "soc": {
            "fn": soc,
            "kwargs": {
                "delta_roam": 50,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "tadbscan": {
            "fn": ta_dbscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "dbstop": {
            "fn": dbstop,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "seqscan": {
            "fn": seqscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap'},
        },
        "infostop": {
            "fn": infostop,
            "kwargs": {
                "r1": 25,
                "r2": 25,
                "dur_min": 5,
                "complete_output": True,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'longitude': 'longitude',
                    'latitude': 'latitude',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'longitude', 'latitude', 'timestamp', 'diameter', 'n_pings', 'end_timestamp', 'duration', 'max_gap', 'location_cluster', 'user_id'},
        },
    }


@pytest.fixture
def empty_xy_case_registry():
    return {
        "grid-based": {
            "fn": grid_based,
            "kwargs": {
                "time_thresh": 120,
                "min_cluster_size": 2,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                    'location_id': 'location_id'
                },
            },
            "expected_cols": {'timestamp', 'duration', 'location_id'},
        },
        "sequential": {
            "fn": detect_stops,
            "kwargs": {
                "delta_roam": 100,
                "dt_max": 60,
                "dur_min": 5,
                "method": "sliding",
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "hdbscan": {
            "fn": st_hdbscan,
            "kwargs": {
                "time_thresh": 60,
                "min_pts": 2,
                "min_cluster_size": 2,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "lachesis": {
            "fn": lachesis,
            "kwargs": {
                "delta_roam": 100,
                "dt_max": 60,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "soc": {
            "fn": soc,
            "kwargs": {
                "delta_roam": 50,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "tadbscan": {
            "fn": ta_dbscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "dbstop": {
            "fn": dbstop,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "seqscan": {
            "fn": seqscan,
            "kwargs": {
                "time_thresh": 60,
                "dist_thresh": 25,
                "min_pts": 2,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration'},
        },
        "infostop": {
            "fn": infostop,
            "kwargs": {
                "r1": 25,
                "r2": 25,
                "dur_min": 5,
                "complete_output": False,
                "traj_cols": {
                    'timestamp': 'timestamp',
                    'x': 'x',
                    'y': 'y',
                    'user_id': 'user_id',
                },
            },
            "expected_cols": {'x', 'y', 'timestamp', 'duration', 'location_cluster', 'user_id'},
        },
    }


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("grid-based", id="grid-based"),
        pytest.param("sequential", id="sequential"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("soc", id="soc"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("infostop", id="infostop"),
    ],
)
def test_empty_dataframe_complete_output(empty_traj, empty_complete_case_registry, algo_name):
    case = empty_complete_case_registry[algo_name]
    result = case["fn"](empty_traj, **case["kwargs"])

    assert result.empty
    # every stop table carries the per-ping cluster label
    assert set(result.columns) == case["expected_cols"] | {"cluster"}


@pytest.mark.parametrize(
    "algo_name",
    [
        pytest.param("grid-based", id="grid-based"),
        pytest.param("sequential", id="sequential"),
        pytest.param("hdbscan", id="hdbscan"),
        pytest.param("lachesis", id="lachesis"),
        pytest.param("soc", id="soc"),
        pytest.param("tadbscan", id="tadbscan"),
        pytest.param("dbstop", id="dbstop"),
        pytest.param("seqscan", id="seqscan"),
        pytest.param("infostop", id="infostop"),
    ],
)
def test_empty_dataframe_xy_output(empty_traj_xy, empty_xy_case_registry, algo_name):
    case = empty_xy_case_registry[algo_name]
    result = case["fn"](empty_traj_xy, **case["kwargs"])

    assert result.empty
    assert set(result.columns) == case["expected_cols"] | {"cluster"}

def test_empty_dataframe_consistency():
    """Test that all algorithms return consistent column structures for empty data."""

    empty_data = pd.DataFrame(columns=['timestamp', 'longitude', 'latitude', 'location_id'])
    traj_cols = {
        'timestamp': 'timestamp', 
        'longitude': 'longitude', 
        'latitude': 'latitude', 
        'location_id': 'location_id'
    }
    
    # Test with complete_output=False for all algorithms
    grid_result = grid_based(empty_data, traj_cols=traj_cols, complete_output=False)
    hdbscan_result = st_hdbscan(empty_data, time_thresh=60, traj_cols=traj_cols, complete_output=False)
    lachesis_result = lachesis(empty_data, delta_roam=100, dt_max=60, traj_cols=traj_cols, complete_output=False)
    
    # All should be empty
    assert grid_result.empty
    assert hdbscan_result.empty
    assert lachesis_result.empty
    
    # Grid-based should have location_id, others should have spatial coordinates
    assert 'location_id' in grid_result.columns
    assert 'longitude' in hdbscan_result.columns
    assert 'latitude' in hdbscan_result.columns
    assert 'longitude' in lachesis_result.columns
    assert 'latitude' in lachesis_result.columns

##########################################
####          HDBSCAN TESTS          ####
##########################################

def test_hdbscan_labels_single_stop(hdbscan_traj):
    """hdbscan_labels detects at least one cluster on clear stop data."""
    labels = hdbscan_labels(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=5,
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    )
    assert (labels >= 0).any(), "Expected at least one cluster"


def test_hdbscan_labels_no_cluster_when_sparse(hdbscan_traj):
    """No cluster forms when min_pts exceeds the number of temporal neighbors."""
    labels = hdbscan_labels(
        hdbscan_traj, time_thresh=5, min_pts=100, min_cluster_size=3, dur_min=5,
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    )
    assert (labels == -1).all(), "Expected all noise when min_pts is too high"


def test_hdbscan_labels_no_cluster_insufficient_duration(hdbscan_traj):
    """No cluster forms when dur_min exceeds actual stop duration."""
    labels = hdbscan_labels(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=60,
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    )
    assert (labels == -1).all(), "Expected all noise when dur_min is too high"


def test_hdbscan_labels_two_stops(hdbscan_traj):
    """hdbscan_labels finds both stops in a two-stop trajectory."""
    labels = hdbscan_labels(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=5,
        traj_cols={'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    )
    n_clusters = labels[labels >= 0].nunique()
    assert n_clusters == 2, f"Expected 2 clusters, got {n_clusters}"


def test_hdbscan_number_labels_matches_stop_table(hdbscan_traj):
    """Number of unique non-noise labels equals number of rows in st_hdbscan output."""
    traj_cols = {'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    labels = hdbscan_labels(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=5,
        traj_cols=traj_cols
    )
    stops = st_hdbscan(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=5,
        traj_cols=traj_cols
    )
    assert labels[labels >= 0].nunique() == len(stops)


def test_st_hdbscan_output_is_valid_stop_df(base_df):
    """st_hdbscan concise output conforms to the stop DataFrame standard."""
    traj_cols = {'user_id': 'uid', 'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    df = loader.from_df(base_df, traj_cols=traj_cols, parse_dates=True, mixed_timezone_behavior='utc')
    first_user = df[traj_cols['user_id']].iloc[0]
    single = df[df[traj_cols['user_id']] == first_user]

    stops = st_hdbscan(
        single, time_thresh=10, min_pts=2, min_cluster_size=2, dur_min=5,
        traj_cols=traj_cols, complete_output=False
    )
    del traj_cols['user_id']
    assert loader._is_stop_df(stops, traj_cols=traj_cols, parse_dates=False)


@pytest.mark.xfail(
    reason=(
        "Known HDBSCAN stability overfragmentation under _base_cdf; "
        "see https://github.com/Watts-Lab/nomad/issues/289."
    ),
    strict=True,
)
def test_st_hdbscan_ground_truth(agent_traj_ground_truth):
    """st_hdbscan detects the expected number of stops on ground-truth data."""
    traj_cols = {'user_id': 'identifier', 'x': 'x', 'y': 'y', 'timestamp': 'unix_timestamp'}
    labels = hdbscan_labels(
        agent_traj_ground_truth, time_thresh=10, min_pts=2, min_cluster_size=2, dur_min=3,
        traj_cols=traj_cols
    )
    n_clusters = labels[labels >= 0].nunique()
    assert 2 <= n_clusters <= 5, f"Expected 2-5 stops on ground truth, got {n_clusters}"


def test_st_hdbscan_multiuser_raises(base_df):
    """st_hdbscan raises ValueError when passed multi-user data."""
    traj_cols = {'user_id': 'uid', 'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    df = loader.from_df(base_df, traj_cols=traj_cols, parse_dates=True, mixed_timezone_behavior='utc')
    with pytest.raises(ValueError, match="Multi-user"):
        st_hdbscan(df, time_thresh=10, traj_cols=traj_cols)


def test_st_hdbscan_per_user_basic(per_user_test_data):
    """st_hdbscan_per_user runs on multi-user data and returns stops for multiple users."""
    df, traj_cols = per_user_test_data
    stops = st_hdbscan_per_user(
        df, time_thresh=10, min_pts=2, min_cluster_size=2, dur_min=5,
        traj_cols=traj_cols
    )
    assert not stops.empty
    assert 'uid' in stops.columns
    assert stops['uid'].nunique() > 1


def test_st_hdbscan_delta_roam(hdbscan_traj):
    """delta_roam (epsilon cut) path runs without error and returns a DataFrame."""
    traj_cols = {'timestamp': 'timestamp', 'x': 'x', 'y': 'y'}
    stops = st_hdbscan(
        hdbscan_traj, time_thresh=5, min_pts=3, min_cluster_size=3, dur_min=5,
        delta_roam=50, traj_cols=traj_cols
    )
    assert isinstance(stops, pd.DataFrame)


def _soc_reference(data, radius, duration, look_back=True, reach_back=False):
    """Full scalar Eps-sequences and pairwise links, independent of the batched expansion."""
    coords = data[['x', 'y']].to_numpy()
    times = data['timestamp'].to_numpy()
    n = len(data)
    first, last = np.arange(n), np.arange(n)
    for anchor in range(n):
        while first[anchor] > 0 and np.linalg.norm(coords[first[anchor] - 1] - coords[anchor]) <= radius:
            first[anchor] -= 1
        while last[anchor] + 1 < n and np.linalg.norm(coords[last[anchor] + 1] - coords[anchor]) <= radius:
            last[anchor] += 1
    core = times[last] - times[first if look_back else np.arange(n)] >= duration * 60

    # linked[i]: pings i and i + 1 share the Eps-sequence of one core ping
    linked = np.zeros(max(n - 1, 0), dtype=bool)
    for anchor in np.flatnonzero(core):
        linked[anchor:last[anchor]] = True
        if reach_back:
            linked[first[anchor]:anchor] = True

    labels = np.full(n, -1)
    anchors = np.full(n, -1)
    run = np.concatenate([[0], np.cumsum(~linked)])
    cluster = -1
    for run_id in np.unique(run):
        run_cores = np.flatnonzero(core & (run == run_id))
        if len(run_cores):
            cluster += 1
            for position in np.flatnonzero(run == run_id):
                labels[position] = cluster
                earlier = run_cores[run_cores <= position]
                anchors[position] = earlier[-1] if len(earlier) else run_cores[0]
    return labels, anchors, core


@pytest.mark.parametrize('reach_back', [False, True])
@pytest.mark.parametrize('look_back', [True, False])
@pytest.mark.parametrize('duration', [0, 0.5, 2, 100])
def test_soc_matches_full_neighborhood_reference(duration, look_back, reach_back):
    rng = np.random.default_rng(440)
    for size in [1, 2, 5, 20, 50]:
        # Discrete coordinates exercise exact radius boundaries and repeated pings.
        data = pd.DataFrame({
            'timestamp': np.cumsum(rng.integers(0, 120, size)),
            'x': rng.integers(-2, 3, size) / 2,
            'y': rng.integers(-2, 3, size) / 2,
        })
        expected, anchors, core = _soc_reference(data, 1, duration, look_back, reach_back)
        result = soc_labels(
            data, delta_roam=1, dur_min=duration, look_back=look_back,
            reach_back=reach_back, return_anchors=True,
        )
        np.testing.assert_array_equal(result['cluster'], expected)
        vectorized = soc_vectorized_labels(
            data, delta_roam=1, dur_min=duration, look_back=look_back,
            reach_back=reach_back, return_anchors=True,
        )
        pd.testing.assert_frame_equal(result, vectorized)
        retained = expected >= 0
        np.testing.assert_array_equal(
            result.loc[retained, 'anchor_time'].to_numpy(dtype=int),
            data['timestamp'].to_numpy()[anchors[retained]],
        )
        assert result.loc[~retained, 'anchor_time'].isna().all()
        assert (expected[core] >= 0).all()


def test_soc_short_sequence_does_not_include_following_gap():
    data = pd.DataFrame({
        'timestamp': [0, 30, 3600], 'x': [0.0, 0.0, 100.0], 'y': [0.0] * 3,
    })
    assert soc_labels(data, delta_roam=1, dur_min=1).tolist() == [-1, -1, -1]
