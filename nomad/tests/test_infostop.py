import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from nomad.stop_detection.infostop import infostop, infostop_labels, infostop_labels_per_user
from nomad.stop_detection.sequential_algs import detect_stops_labels
from nomad.visit_attribution.visit_attribution import point_in_polygon


@pytest.fixture
def home_work_home():
    """Two pings each at home, work, then home again, five minutes apart."""
    return pd.DataFrame({
        "x": [0., 0., 100., 100., 0., 0.],
        "y": 0.,
        "timestamp": np.arange(6) * 300,
    })


def test_infostop_labels_separate_visits_to_recurring_location(home_work_home):
    labels = infostop_labels(home_work_home, r1=5, r2=10, return_location_clusters=True)

    assert labels["cluster"].tolist() == [0, 0, 1, 1, 2, 2]
    assert labels["location_cluster"].tolist() == [0, 0, 1, 1, 0, 0]


def test_infostop_stop_table_keeps_location_cluster(home_work_home):
    stops = infostop(home_work_home, r1=5, r2=10, complete_output=True)

    assert stops["cluster"].tolist() == [0, 1, 2]
    assert stops["location_cluster"].tolist() == [0, 1, 0]
    assert stops["location_cluster"].dtype == "Int64"


@pytest.mark.parametrize("method,expected_coords,expected_duration", [
    ("centroid", [2.05, 0.25], 15),
    ("first", [4 / 3, 1 / 3], 10),
    ("medoid", [4 / 3, 1 / 3], 10),
])
def test_infostop_reports_a_centroid_for_each_scan_anchor(method, expected_coords, expected_duration):
    data = pd.DataFrame({
        "x": [0., 1., 3., 4.2],
        "y": [0., 1., 0., 0.],
        "timestamp": np.arange(4) * 300,
    })

    stops = infostop(data, r1=3, r2=1, method=method)

    np.testing.assert_allclose(stops[["x", "y"]].iloc[0], expected_coords)
    assert stops["duration"].tolist() == [expected_duration]


def test_infomap_uses_stop_centroids_with_medoid_scan(home_work_home):
    # The two stop centroids are 5 units apart and their medoids are 6 units apart.
    home_work_home["x"] = [0., 0., 3., 6., 6., 6.]

    labels = infostop_labels(home_work_home, r1=3, r2=5.5, return_location_clusters=True)

    assert labels["location_cluster"].tolist() == [0] * 6
    visits = infostop(home_work_home, r1=3, r2=5.5, coord_agg="medoid")
    assert visits["location_cluster"].tolist() == [0]
    assert visits["x"].tolist() == [3.]


def test_infostop_supports_custom_location_cluster_column(home_work_home):
    stops = infostop(home_work_home, r1=5, r2=10, traj_cols={"location_cluster": "place"})

    assert stops["place"].tolist() == [0, 1, 0]


def test_infostop_uses_canonical_output_names_with_mapped_coordinates(home_work_home):
    data = home_work_home.rename(columns={"x": "east", "y": "north"})

    stops = infostop(
        data, r1=5, r2=10, keep_col_names=False, traj_cols={"x": "east", "y": "north"},
    )

    assert stops[["x", "y"]].to_numpy().tolist() == [[0, 0], [100, 0], [0, 0]]


def test_infostop_keeps_visits_with_duplicate_ping_indexes(home_work_home):
    data = home_work_home.set_axis([0, 1, 0, 1, 0, 1])

    pd.testing.assert_frame_equal(infostop(data, 5, 10), infostop(home_work_home, 5, 10))

    users = pd.concat([data.assign(user_id=user) for user in ["a", "b"]])
    users = users.sort_index(kind="stable")
    expected = infostop_labels_per_user(users.reset_index(drop=True), 5, 10)
    pd.testing.assert_series_equal(infostop_labels_per_user(users, 5, 10), expected.set_axis(users.index))


def test_infostop_links_centroids_across_antimeridian():
    data = pd.DataFrame({
        "longitude": [179.9999, -179.9999, 179.9998, 179.9998],
        "latitude": 0.,
        "timestamp": [0, 300, 900, 1200],
    })

    labels = infostop_labels(
        data, r1=25, r2=50, dt_max=5, method="first", return_location_clusters=True,
    )

    assert labels["cluster"].tolist() == [0, 0, 1, 1]
    assert labels["location_cluster"].tolist() == [0, 0, 0, 0]


def test_radius_graph_joins_adjacent_events(home_work_home):
    home_work_home["x"] = [0., 0., 4., 4., 0., 0.]
    labels = infostop_labels(home_work_home, r1=1, r2=5, return_location_clusters=True)

    # Three stationary events at one location form one uninterrupted visit.
    assert labels["cluster"].tolist() == [0] * 6
    assert labels["location_cluster"].tolist() == [0] * 6


def test_noise_splits_visits_to_same_location(home_work_home):
    home_work_home["x"] = [0., 0., 100., 0., 0., 0.]
    labels = infostop_labels(home_work_home, r1=1, r2=1, return_location_clusters=True)

    assert labels["cluster"].tolist() == [0, 0, -1, 1, 1, 1]
    assert labels["location_cluster"].tolist() == [0, 0, -1, 0, 0, 0]


def test_ignored_noise_joins_visits_to_same_location(home_work_home):
    home_work_home["x"] = [0., 0., 100., 0., 0., 100.]
    labels = infostop_labels(home_work_home, r1=1, r2=1, merge_stop_method="ignore")

    assert labels.tolist() == [0, 0, -1, 0, 0, -1]


def test_gap_longer_than_dt_max_splits_visits(home_work_home):
    home_work_home["x"] = 0.
    home_work_home["timestamp"] = [0, 300, 3600, 3900, 7200, 7500]
    labels = infostop_labels(home_work_home, r1=1, r2=1, dt_max=10, return_location_clusters=True)

    assert labels["cluster"].tolist() == [0, 0, 1, 1, 2, 2]
    assert labels["location_cluster"].tolist() == [0] * 6


def test_geographic_radii_are_meters():
    # 0.001 degrees of longitude at 60N is about 56 m.
    data = pd.DataFrame({
        "longitude": [0., 0.0001, 0.001, 0.0011],
        "latitude": 60.,
        "timestamp": np.arange(4) * 300,
    })
    labels = infostop_labels(data, r1=6, r2=75, return_location_clusters=True)

    assert labels["location_cluster"].tolist() == [0, 0, 0, 0]


def test_medoid_scan_matches_naive_infostop_scan():
    rng = np.random.default_rng(8)
    coords = rng.normal(size=(500, 2)) + np.repeat(np.arange(10) * 10, 50)[:, None]
    times = np.arange(500) * 60
    data = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "timestamp": times})

    labels = detect_stops_labels(data, delta_roam=2, dur_min=5, dt_max=10, method="medoid")

    expected = np.full(len(coords), -1)
    stop, start = 0, 0
    while start < len(coords):
        end = start + 1
        while end < len(coords):
            window = coords[start:end]
            distances = np.linalg.norm(window[:, None] - window[None, :], axis=2)
            medoid = window[distances.sum(axis=1).argmin()]
            if np.linalg.norm(coords[end] - medoid) > 2:
                break
            end += 1
        if times[end - 1] - times[start] >= 300:
            expected[start:end] = stop
            stop += 1
            start = end
        else:
            start += 1
    np.testing.assert_array_equal(labels, expected)


def test_medoid_scan_retries_after_short_candidate():
    # Pings 0 and 1 form a short failed event. Rescanning from ping 1 would
    # yield a stop at pings 1-3.
    data = pd.DataFrame({"x": [0., 1.5, 3., 3.], "y": 0., "timestamp": [0, 60, 120, 420]})

    labels = detect_stops_labels(data, delta_roam=2, dur_min=5, dt_max=10, method="medoid")

    assert labels.tolist() == [-1, 0, 0, 0]


@pytest.fixture
def buildings():
    return gpd.GeoDataFrame(
        {"building_id": ["home", "work"]},
        geometry=[box(-5, -5, 5, 5), box(95, -5, 105, 5)],
        crs="EPSG:3857",
    )


def test_stop_centroid_weights_by_duration_within_user(buildings):
    stops = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 2],
        "location_cluster": 0,
        "east": [0., 100., 0., 0., 100.],
        "north": 0.,
        "minutes": [1, 30, 15, 15, 1],
    }, index=[5, 6, 7, 8, 9])
    options = dict(location_id="building_id", data_crs="EPSG:3857",
                   traj_cols={"x": "east", "y": "north", "duration": "minutes"})

    direct = point_in_polygon(stops, buildings, **options)
    grouped = point_in_polygon(stops, buildings, cluster_label="location_cluster", weight_col="minutes", **options)
    unweighted = point_in_polygon(stops, buildings, cluster_label="location_cluster", **options)
    assert unweighted.isna().all()

    assert direct.tolist() == ["home", "work", "home", "home", "work"]
    assert grouped.tolist() == ["work", "work", "home", "home", "home"]
    assert grouped.index.equals(stops.index)


def test_stop_majority_rejects_duplicate_indices(buildings):
    stops = pd.DataFrame({
        "x": [0., 100.], "y": 0., "duration": 10, "location_cluster": [0, 1],
    }, index=[0, 0])
    with pytest.raises(ValueError, match="Duplicate indices"):
        point_in_polygon(stops, buildings, method="majority", cluster_label="location_cluster",
                         location_id="building_id", data_crs="EPSG:3857")


@pytest.mark.parametrize("weight_col, expected", [
    (None, ["work"] * 2 + ["home"] * 3),
    ("n_pings", ["work"] * 5),
    ("duration", ["home"] * 5),
])
def test_stop_majority_uses_first_match_for_tied_votes(buildings, weight_col, expected):
    stops = pd.DataFrame({
        "x": [100., 0., 0., 100., 0.],
        "y": 0.,
        "location_cluster": [0, 0, 1, 1, 1],
        "start_timestamp": np.arange(5) * 3600,
        "duration": [5, 30, 10, 15, 10],
        "n_pings": [4, 4, 2, 9, 3],
    })
    location = point_in_polygon(
        stops, buildings, method="majority", cluster_label="location_cluster",
        weight_col=weight_col, location_id="building_id", data_crs="EPSG:3857",
    )
    assert location.tolist() == expected


def test_stop_centroid_uses_spherical_mean_across_antimeridian():
    stops = pd.DataFrame({
        "latitude": 0., "longitude": [179., -179.], "location_cluster": 0,
        "start_datetime": pd.to_datetime(["2025-01-01", "2025-01-02"]),
    })
    stops["end_datetime"] = stops["start_datetime"] + pd.Timedelta(hours=1)
    stops["n_pings"] = [3, 1]
    buildings = gpd.GeoDataFrame({"building_id": ["A"]}, geometry=[box(179.4, -1, 179.6, 1)], crs=4326)
    location = point_in_polygon(
        stops, buildings, cluster_label="location_cluster", location_id="building_id", weight_col="n_pings", data_crs=4326,
    )
    assert location.tolist() == ["A", "A"]


def test_majority_maps_stop_clusters_to_polygons(buildings):
    # Cluster 0 has two stops in "home" and one outside; cluster 1 falls in no polygon.
    stops = pd.DataFrame({
        "x": [0., 1., 50., 300.],
        "y": 0.,
        "timestamp": np.arange(4) * 3600,
        "duration": 10,
        "location_cluster": [0, 0, 0, 1],
    })
    location = point_in_polygon(
        stops, buildings, method="majority", cluster_label="location_cluster",
        location_id="building_id", data_crs="EPSG:3857",
    )

    assert location.tolist()[:3] == ["home"] * 3
    assert pd.isna(location.iloc[3])

    with pytest.raises(ValueError, match="cluster_label"):
        point_in_polygon(stops, buildings, method="majority", data_crs="EPSG:3857")


def test_infostop_location_clusters_map_to_buildings(home_work_home, buildings):
    stops = infostop(home_work_home, r1=5, r2=10, complete_output=True)
    location = point_in_polygon(
        stops, buildings, method="majority", cluster_label="location_cluster",
        location_id="building_id", data_crs="EPSG:3857",
    )

    assert location.tolist() == ["home", "work", "home"]


def test_location_cluster_attributes_visit_outside_polygon(home_work_home, buildings):
    # The second home visit lands just outside the home polygon.
    home_work_home["x"] = [0., 0., 100., 100., 6., 6.]
    pings = home_work_home.join(infostop_labels(home_work_home, r1=5, r2=10, return_location_clusters=True))
    location = point_in_polygon(
        pings, buildings, method="majority", cluster_label="location_cluster",
        location_id="building_id", data_crs="EPSG:3857",
    )

    assert location.tolist() == ["home", "home", "work", "work", "home", "home"]


@pytest.mark.parametrize("method", ["majority", "centroid"])
def test_location_clusters_are_attributed_per_user(home_work_home, buildings, method):
    # Both users' first location is location_cluster 0: home for u1, work for u2.
    u1 = home_work_home.assign(user_id="u1")
    u2 = home_work_home.assign(user_id="u2", x=[100., 100., 0., 0., 100., 100.])
    pings = pd.concat([u1, u2], ignore_index=True)
    pings = pings.join(infostop_labels_per_user(pings, r1=5, r2=10, return_location_clusters=True))
    location = point_in_polygon(
        pings, buildings, method=method, cluster_label="location_cluster",
        location_id="building_id", data_crs="EPSG:3857",
    )

    assert location.tolist() == ["home"] * 2 + ["work"] * 2 + ["home"] * 2 + ["work"] * 2 + ["home"] * 2 + ["work"] * 2
