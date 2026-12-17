import geopandas as gpd
import warnings
import pandas as pd
import pyproj
import infomap
import numpy as np
from scipy import sparse
from sklearn.cluster import DBSCAN
from sklearn.neighbors import radius_neighbors_graph
import nomad.io.base as loader
from nomad.constants import DEFAULT_SCHEMA, EARTH_RADIUS_METERS
from nomad.metrics.metrics import _centroid

# TO DO: change to stops_to_poi
def point_in_polygon(data, poi_table, method='centroid', data_crs=None, max_distance=0,
                     cluster_label=None, location_id=None, recompute_location=True, traj_cols=None,
                     weight_col=None, **kwargs):
    """
    Assign stops or clusters of pings to polygons in `poi_table`.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Pings or stops. An end time or duration identifies a stop table.
    poi_table : gpd.GeoDataFrame
        Polygons to match against, with CRS set and optional ID column.
    method : {'centroid', 'majority'}, default 'centroid'
        'centroid' matches the cluster centroid to a polygon. 'majority'
        matches each row separately and selects the polygon with the most
        votes. Unmatched rows do not vote. For stops, ties go to the first
        of the tied polygons visited in input order.
    data_crs : str or pyproj.CRS, optional
        Coordinate reference system of the input coordinates.
    max_distance : float, default 0
        Use the nearest polygon within this distance. At zero, the
        coordinates must fall inside a polygon.
    cluster_label : str, optional
        Column identifying clusters within each user. For stops, pass
        'location_cluster' to assign one polygon to each cluster of stops.
        Without this argument, 'centroid' matches each stop's coordinates
        independently and 'majority' raises ValueError. For pings, the
        default is 'cluster_label' or 'cluster', in that order.
    location_id : str, optional
        Column in `poi_table` containing the output ID; uses the GeoDataFrame index if None.
    recompute_location : bool, default True
        For 'majority' on pings, set to False to reuse existing polygon IDs
        in the column named by `location_id` (default 'location_id').
    traj_cols : dict, optional
        Trajectory-column mappings.
    weight_col : str, optional
        Column in `data` giving each stop's weight within a cluster, e.g.
        'duration' or 'n_pings'. Weights apply to the coordinate mean for
        'centroid' and are summed per polygon for 'majority'. By default,
        each stop has equal weight. Only used for grouped stops.
    **kwargs
        Passed through to `poi_map` or the trajectory-column parser.

    Returns
    -------
    pd.Series
        Polygon IDs indexed like `data`. All rows in a cluster receive the
        same ID, including unmatched rows in a vote. Unassigned clusters
        and clusters without a match receive a missing value.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    is_stop_table = (
        loader._has_end_cols(data.columns, traj_cols_temp)
        or loader._has_duration_cols(data.columns, traj_cols_temp)
    )
    if method not in ('centroid', 'majority'):
        raise ValueError(f"Unknown visit attribution method '{method}'.")
    if is_stop_table:
        if cluster_label is None:
            if method == 'majority':
                raise ValueError("Method 'majority' on a stop table requires cluster_label, e.g. 'location_cluster'.")
            return poi_map(data, poi_table, max_distance, data_crs, location_id, traj_cols, **kwargs)
    elif not cluster_label:
        if 'cluster_label' in data.columns:
            cluster_label = 'cluster_label'
        elif 'cluster' in data.columns:
            cluster_label = 'cluster'
        else:
            raise ValueError("Argument cluster_label is required for visit attribution of labeled pings.")

    group_cols = [cluster_label]
    if traj_cols_temp['user_id'] in data.columns:
        group_cols.append(traj_cols_temp['user_id'])

    if method == 'centroid':
        _, _, use_lon_lat = loader._fallback_spatial_cols(data.columns, traj_cols, kwargs)
        coord_keys = ('latitude', 'longitude') if use_lon_lat else ('x', 'y')
        coord_cols = [traj_cols_temp[key] for key in coord_keys]

    if is_stop_table:
        group = data.groupby(group_cols, sort=False, observed=True).ngroup().mask(
            data[cluster_label].isin([-1, '-1'])
        )
        if method == 'centroid':
            coords = data[coord_cols].to_numpy()
            weights = data[weight_col].to_numpy() if weight_col is not None else None
            centers = {
                label: _centroid(
                    coords[rows], metric='haversine' if use_lon_lat else 'euclidean',
                    weight=weights[rows] if weights is not None else None,
                )
                for label, rows in data.groupby(group, sort=False).indices.items()
            }
            centers = pd.DataFrame.from_dict(centers, orient='index', columns=coord_cols)
            locations = poi_map(centers, poi_table, max_distance, data_crs, location_id, traj_cols, **kwargs)
        else:
            location = poi_map(data, poi_table, max_distance, data_crs, location_id, traj_cols, **kwargs)
            weights = data[weight_col] if weight_col is not None else 1
            votes = pd.DataFrame({'group': group, 'location': location, 'weight': weights})
            # Keep polygons in input order so idxmax resolves ties by first match.
            totals = votes.groupby(['group', 'location'], sort=False, observed=True, as_index=False)['weight'].sum()
            winners = totals.groupby('group', sort=False)['weight'].idxmax()
            locations = totals.loc[winners].set_index('group')['location'].rename(location.name)
        return group.map(locations).rename(locations.name)

    clustered_pings = data.loc[data[cluster_label] != -1]
    if method == 'majority':
        if not recompute_location and (location_id or 'location_id') in data.columns:
            location = clustered_pings[location_id or 'location_id']
        else:
            location = poi_map(clustered_pings, poi_table, max_distance, data_crs, location_id, traj_cols, **kwargs)
        locations = location.groupby([clustered_pings[col] for col in group_cols]).agg(
            lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    else:
        if use_lon_lat:
            warnings.warn("Averaging longitude and latitude ignores the curvature of the Earth.")
        centers = clustered_pings.groupby(group_cols)[coord_cols].mean()
        locations = poi_map(centers, poi_table, max_distance, data_crs, location_id, traj_cols, **kwargs)
    return data[group_cols].join(locations, on=group_cols)[locations.name]


# change to point_in_polygon, move to filters.py
def poi_map(data, poi_table, max_distance=0, data_crs=None, location_id=None, traj_cols=None, **kwargs):
    """
    Assign each point in `data` to a polygon in `poi_table`, using containment when
    `max_distance==0` or the nearest neighbor within `max_distance` otherwise.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input points, either as a DataFrame with coordinate columns or a GeoDataFrame.
    poi_table : gpd.GeoDataFrame
        Polygons to match against, indexed or with `location_id` column.
    traj_cols : list of str, optional
        Names of the coordinate columns in `data` when it is a DataFrame.
    max_distance : float, default 0
        Maximum search radius for nearest‐neighbor matching; zero invokes a point‐in‐polygon test.
    data_crs : str or pyproj.CRS, optional
        CRS for `data` if it is a DataFrame; ignored for GeoDataFrames.
    location_id : str, optional
        Name of the geometry ID column in `poi_table`; uses the GeoDataFrame index if not provided.
    **kwargs
        Passed to trajectory‐column parsing helper.

    Returns
    -------
    pd.Series
        Indexed like `data`, with each entry set to the matching polygon’s ID (from
        `location_id` or `poi_table.index`). Points not contained or beyond `max_distance`
        yield NaN. When multiple polygons overlap a point, only the first match is kept.
    """
    if data.index.has_duplicates:
        raise ValueError("Duplicate indices in data. Reset the index before matching polygons.")

    # column name handling
    traj_cols = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
        
    if poi_table.crs is None:
        raise ValueError(f"poi_table must have crs attribute for spatial join.")
   
    # Determine which geometry to use
    if isinstance(data, gpd.GeoDataFrame):
        pings_gdf = data.geometry
        # if geodataframe, data_crs is ignored but we Raise if conflicting crs because it is suspect
        if data_crs and not pyproj.CRS(pings_gdf.crs).equals(pyproj.CRS(data_crs)):
            raise ValueError(f"Provided CRS {data_crs} conflicts with traj CRS {data.crs}.")

    if isinstance(data, pd.DataFrame):
        coord_key1, coord_key2, use_lon_lat = loader._fallback_spatial_cols(data.columns, traj_cols, kwargs) 

        if use_lon_lat:
            if data_crs:
                data_crs = pyproj.CRS(data_crs)
                if data_crs.is_projected:
                    warnings.warn(f"Provided CRS {data_crs.name} is a projected coordinate system, but "
                                 "spherical ('longitude', 'latitude') coordinates were passed. Did you mean to pass data_crs='EPSG:4326'?"
                                 )
            else: # we assume EPSG:4326
                warnings.warn("Argument `data_crs` not provided, assuming EPSG:4326 for ('longitude', 'latitude') coordinates")
                data_crs = pyproj.CRS("EPSG:4326")
            
            pings_gdf= gpd.points_from_xy(
                data[traj_cols['longitude']],
                data[traj_cols['latitude']],
                crs=data_crs) # order matters: lon first
        else:
            if not data_crs:
                raise ValueError(f"data_crs must be provided when using projected coordinates.")
            data_crs = pyproj.CRS(data_crs)
            if data_crs.is_geographic:
                warnings.warn(f"Provided CRS {data_crs.name} is a geographic coordinate system. "
                             "This will lead to errors if passed coordinates ('x', 'y') are projected."
                             f"Did you mean to use {poi_table.crs}?"
                             )
            pings_gdf= gpd.points_from_xy(
                data[traj_cols['x']],
                data[traj_cols['y']],
                crs=data_crs)
    else:
        raise TypeError("`data` must be a pandas DataFrame or a GeoDataFrame.")

    if not data_crs.equals(pyproj.CRS(poi_table.crs)):
        poi_table = poi_table.to_crs(data_crs)
        warnings.warn("CRS for `poi_table` does not match crs for `data`. Reprojecting...")

    out_col = location_id if location_id is not None else "location_id"
    # choose where IDs come from: poi_table column (if it exists) else poi_table.index
    use_col = (location_id is not None) and (location_id in poi_table.columns)

    if location_id is None:
        warnings.warn("location_id not provided; using poi_table.index for spatial join.")
    elif not use_col:
        warnings.warn(f"{location_id} column not found in poi_table; using poi_table.index for spatial join.")
        
    if max_distance>0:
        if data_crs.is_geographic:
            warnings.warn(f"Provided CRS {data_crs.name} is a geographic coordinate system. "
                             "This will lead to errors when computing euclidean distances."
                             f"Did you mean to use `max_distance=0'?"
                         )        
        
        p_idx, idx = poi_table.sindex.nearest(pings_gdf, max_distance=max_distance, return_all=False)

        values = poi_table.iloc[idx][location_id] if use_col else pd.Series(poi_table.iloc[idx].index)
        return values.set_axis(data.index[p_idx]).rename(out_col).reindex(data.index)

    else: # default max_distance = 0
        p_idx, idx = poi_table.sindex.query(pings_gdf, predicate="within") # boundary counts; use "contains" to exclude it
        values = poi_table.iloc[idx][location_id] if use_col else pd.Series(poi_table.iloc[idx].index)
        
        s = values.set_axis(data.index[p_idx]).rename(out_col)
        s = s[~s.index.duplicated()]          # keep first match per ping
        return s.reindex(data.index)

def oracle_map(data, true_visits, traj_cols=None, **kwargs):
    """
    Map elements in traj to ground truth location based solely on time.

    Parameters
    ----------
    data : pd.DataFrame
        The trajectory DataFrame containing x and y coordinates.
    true_visits : pd.DataFrame
        A visitation table containing location IDs, start times, and durations/end times.       
    traj_cols : list
        The columns in the trajectory DataFrame to be used for mapping.
    **kwargs : dict
        Additional keyword arguments.
    
    Returns
    -------
    pd.Series
        A Series containing the location IDs corresponding to the pings in the trajectory.
    """
    true_visits = true_visits.copy()
    data = data.copy()
       
    # determine temporal columns to use
    t_key_l, use_datetime_l = loader._fallback_time_cols_dt(data.columns, traj_cols, kwargs)
    t_key_r, use_datetime_r = loader._fallback_time_cols_dt(true_visits.columns, traj_cols, kwargs)

    
    traj_cols = loader._parse_traj_cols(true_visits.columns, traj_cols, kwargs) #load defaults
    if use_datetime_l != use_datetime_r:
        raise ValueError(f"Mismatch in temporal columns {traj_cols[t_key_l]} vs {traj_cols[t_key_r]}.")

    # check is diary table
    end_col_present = loader._has_end_cols(true_visits.columns, traj_cols)
    duration_col_present = loader._has_duration_cols(true_visits.columns, traj_cols)
    if not (end_col_present or duration_col_present):
        raise ValueError("Missing required (end or duration) temporal columns for true_visits dataframe.")

    if traj_cols['location_id'] not in true_visits.columns:
        raise ValueError(f"Missing {traj_cols[location_id]} column in {true_visits.columns}."
                        "pass `location_id` as keyword argument or in traj_cols."
                        )
    
    end_t_key = 'end_datetime' if use_datetime_r else 'end_timestamp'
    if not end_col_present:
        if use_datetime_r:
            true_visits[end_t_key] = true_visits[traj_cols[t_key_r]] + pd.to_timedelta(true_visits[traj_cols['duration']]*60, unit='s')
        else:
            true_visits[end_t_key] = true_visits[traj_cols[t_key_r]] + true_visits[traj_cols['duration']]*60

    
    # t_key_l and t_key_r match in type, and end_t_key exists
    data[traj_cols['location_id']] = pd.NA
    for idx, row in true_visits.loc[~true_visits[traj_cols['location_id']].isna()].iterrows():
        start, end, loc = row[traj_cols[t_key_r]], row[traj_cols[end_t_key]], row[traj_cols['location_id']]
        data.loc[(data[traj_cols[t_key_l]]>=start)&(data[traj_cols[t_key_l]]<end), traj_cols['location_id']] = loc
        
    return data[traj_cols['location_id']]


def dawn_time(day_part, dawn_hour=6):
    s,e = day_part
    return np.min([(e.hour*60 + e.minute),dawn_hour*60]) - np.min([(s.hour*60 + s.minute),dawn_hour*60]) 

def dusk_time(day_part, dusk_hour=19):
    s,e = day_part
    return np.max([(e.hour*60 + e.minute)-dusk_hour*60,0]) - np.max([(s.hour*60 + s.minute)-dusk_hour*60, 0])

def slice_datetimes_interval_fast(start, end):
    full_days = (datetime.combine(end, time.min) - datetime.combine(start, time.max)).days
    if full_days >= 0:
        day_parts = [(start.time(), time.max), (time.min, end.time())]
    else:
        full_days = 0
        day_parts = [(start.time(), end.time()), (start.time(), start.time())]
    return full_days, day_parts

def duration_at_night_fast(start, end, dawn_hour = 6, dusk_hour = 19):
    full_days, (part1, part2) = slice_datetimes_interval_fast(start, end)
    total_dawn_time = dawn_time(part1, dawn_hour)+dawn_time(part2, dawn_hour)
    total_dusk_time = dusk_time(part1, dusk_hour)+dusk_time(part2, dusk_hour)
    return int(total_dawn_time + total_dusk_time + full_days*(dawn_hour + (24-dusk_hour))*60)

def clip_stays_date(traj, dates, dawn_hour = 6, dusk_hour = 19):
    start = pd.to_datetime(traj['start_datetime'])
    duration = traj['duration']

    # Ensure timezone-aware clipping bounds
    tz = start.dt.tz
    date_0 = pd.Timestamp(parse(dates[0]), tz=tz)
    date_1 = pd.Timestamp(parse(dates[1]), tz=tz)

    end = start + pd.to_timedelta(duration, unit='m')

    # Clip to date range
    start_clipped = start.clip(lower=date_0, upper=date_1)
    end_clipped = end.clip(lower=date_0, upper=date_1)

    # Recompute durations
    duration_clipped = ((end_clipped - start_clipped).dt.total_seconds() // 60).astype(int)
    duration_night = [duration_at_night_fast(s, e, dawn_hour, dusk_hour) for s, e in zip(start_clipped, end_clipped)]

    return pd.DataFrame({
        'id': traj['id'].values,
        'start': start_clipped,
        'duration': duration_clipped,
        'duration_night': duration_night,
        'location': traj['location']
    })

def count_nights(usr_polygon, dawn_hour = 6, dusk_hour = 19, min_dwell = 10):   
    nights = set()
    weeks = set()

    for _, row in usr_polygon.iterrows():
        d = row['start']
        d = pd.to_datetime(d)
        full_days, (part1, part2) = slice_datetimes_interval_fast(d, d + pd.to_timedelta(row['duration'], unit='m'))

        dawn1 = dawn_time(part1, dawn_hour)
        dusk1 = dusk_time(part1, dusk_hour)
        dawn2 = dawn_time(part2, dawn_hour)
        dusk2 = dusk_time(part2, dusk_hour)

        if full_days == 0:
            if dawn1 >= min_dwell:
                night = d - timedelta(days=1)
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())

            if (dusk1 + dawn2) >= min_dwell:
                night = d
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())

            if dusk2 >= min_dwell:
                night = d + timedelta(days=1)
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())
        else:
            if dawn1 >= min_dwell:
                night = d - timedelta(days=1)
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())

            for t in range(full_days + 1):
                night = d + timedelta(days=t)
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())

            if dusk2 >= min_dwell:
                night = d + timedelta(days=full_days + 1)
                nights.add(night.date())
                weeks.add((night - timedelta(days=night.weekday())).date())

    identifier = usr_polygon['id'].iloc[0]
    location = usr_polygon['location'].iloc[0]

    return pd.DataFrame([{
        'id': identifier,
        'location': location,
        'night_count': len(nights),
        'week_count': len(weeks)
    }])


def night_stops(stop_table, user='user', dawn_hour = 6, dusk_hour = 19, min_dwell = 10):
    # Date range
    start_date = str(stop_table['start_datetime'].min().date())
    weeks = stop_table['start_datetime'].dt.strftime('%Y-%U')
    num_weeks = weeks.nunique()

    # turn dates to datetime
    stop_table['start_datetime'] = pd.to_datetime(stop_table['start_datetime'])

    if 'id' not in stop_table.columns:
        stop_table['id'] = user

    end_date = (parse(start_date) + timedelta(weeks=num_weeks)).date().isoformat()
    dates = (start_date, end_date)
    df_clipped = clip_stays_date(stop_table, dates, dawn_hour, dusk_hour)
    df_clipped = df_clipped[(df_clipped['duration'] > 0) & (df_clipped['duration_night'] >= 15)]

    return df_clipped.groupby(['id', 'location'], group_keys=False).apply(count_nights(dawn_hour, dusk_hour, min_dwell)).reset_index(drop=True)


def _infomap_labels(coords, radius, metric, seed=123, num_trials=50):
    """Infostop's location clustering: Infomap on a radius graph of coordinates."""
    # Nodes: unique coordinates; counts = how many rows share each one.
    points, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    # Edges: one per pair of nodes within `radius`. Weight: the larger count of
    # the pair, so often-visited places pull in their neighbours.
    edges = sparse.triu(radius_neighbors_graph(points, radius, metric=metric), k=1).tocoo()
    weights = np.maximum(counts[edges.row], counts[edges.col])
    # Isolated nodes stay out of the network, since Infomap could put a node
    # without flow in any module, and keep their node id as their location.
    # Linked nodes take their module id, offset so the two cannot collide.
    labels = np.arange(len(points))
    if edges.nnz:  # Infomap cannot run on an empty network
        network = infomap.Network()
        network.add_links(np.column_stack([edges.row, edges.col, weights]).astype(float))
        result = infomap.run(network, directed=False, two_level=True, seed=seed, num_trials=num_trials)
        for node, module in result.modules().items():
            labels[node] = len(points) + module
    return labels[inverse.ravel()]


def _detect_locations(
    data,
    epsilon=100,
    min_pts=1,
    return_locations=False,
    method='dbscan',
    algorithm=None,
    algorithm_kwargs=None,
    traj_cols=None,
    **kwargs,
):
    """Assign location IDs to one user's coordinate rows."""
    coord_key1, coord_key2, use_lon_lat = loader._fallback_spatial_cols(
        data.columns, traj_cols, kwargs
    )
    if return_locations and use_lon_lat:
        raise NotImplementedError(
            "Location geometry summaries require projected coordinates"
        )

    column_overrides = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False, defaults={}
    )
    traj_cols_temp = loader._update_schema(DEFAULT_SCHEMA, column_overrides)
    location_key = (
        'location_cluster' if method == 'infomap' or 'location_cluster' in column_overrides
        else 'location_id'
    )
    location_col = traj_cols_temp[location_key]
    if data.empty:
        location_clusters = pd.Series(index=data.index, dtype='Int64', name=location_col)
        if not return_locations:
            return location_clusters

        locations = gpd.GeoDataFrame(
            {
                location_col: pd.Series(dtype='Int64'),
                'n_stops': pd.Series(dtype='Int64'),
                'center': gpd.GeoSeries([]),
                'extent': gpd.GeoSeries([]),
            },
            geometry='center',
        )
        return location_clusters, locations

    coords = data[
        [traj_cols_temp[coord_key1], traj_cols_temp[coord_key2]]
    ].to_numpy(dtype='float64')

    if method == 'custom':
        options = dict(algorithm_kwargs or {})
        options['traj_cols'] = traj_cols_temp
        labels = np.asarray(algorithm(data=data, **options))
        if labels.ndim != 1 or len(labels) != len(data):
            raise ValueError(
                "Custom location-detection algorithms must return one label per row"
            )
    else:
        if use_lon_lat:
            cluster_coords = np.radians(coords[:, [1, 0]])
            cluster_epsilon = epsilon / EARTH_RADIUS_METERS
            metric = 'haversine'
        else:
            cluster_coords = coords
            cluster_epsilon = epsilon
            metric = 'euclidean'

        if method == 'infomap':
            labels = _infomap_labels(
                cluster_coords, cluster_epsilon, metric, **(algorithm_kwargs or {})
            )
        else:
            labels = DBSCAN(
                eps=cluster_epsilon,
                min_samples=min_pts,
                metric=metric,
                algorithm='ball_tree',
            ).fit_predict(cluster_coords)

    noise = pd.isna(labels)
    noise[~noise] = labels[~noise] == -1
    location_clusters = np.empty(len(labels), dtype='int64')
    location_clusters[~noise] = pd.factorize(labels[~noise], sort=False)[0]
    next_cluster = location_clusters[~noise].max() + 1 if (~noise).any() else 0
    location_clusters[noise] = np.arange(
        next_cluster, next_cluster + noise.sum()
    )
    location_clusters = pd.Series(location_clusters, index=data.index, name=location_col)

    if not return_locations:
        return location_clusters

    locations = _summarize_locations(
        data, location_clusters, traj_cols=traj_cols, **kwargs
    )
    return location_clusters, locations


def detect_locations(
    data,
    epsilon=100,
    min_pts=1,
    return_locations=False,
    method='dbscan',
    algorithm=None,
    algorithm_kwargs=None,
    traj_cols=None,
    **kwargs
):
    """
    Cluster stops by their coordinates and return a cluster label for each stop.

    Parameters
    ----------
    data : pd.DataFrame
        Stop table with x/y or longitude/latitude columns.
    epsilon : float, default 100
        Maximum distance between neighboring stops. Units match projected
        coordinates or are meters for longitude/latitude coordinates.
    min_pts : int, default 1
        DBSCAN core threshold: minimum number of stops within ``epsilon``
        of a stop, including the stop itself.
    return_locations : bool, default False
        If True, also return a GeoDataFrame summarizing each location. Location
        summaries currently require projected x/y coordinates.
    method : {'dbscan', 'infomap', 'custom'}, default 'dbscan'
        With ``'infomap'``, stops within ``epsilon`` are linked and Infomap
        clusters the resulting network. Only DBSCAN uses ``min_pts``.
    algorithm : callable, optional
        Location-detection callable required when ``method='custom'``. It must
        return one label per input row.
    algorithm_kwargs : dict, optional
        Arguments for a custom location-detection callable, or ``seed`` and
        ``num_trials`` for ``method='infomap'``.
    traj_cols : dict, optional
        Column name mappings for coordinates and the output label. Set
        ``location_cluster`` to name the result for any method. DBSCAN and
        custom methods also support the existing ``location_id`` mapping.
    **kwargs
        Additional arguments passed to column detection

    Returns
    -------
    pd.Series or tuple of (pd.Series, gpd.GeoDataFrame)
        Stop cluster labels aligned with ``data.index`` and, when requested, location
        centers, extents, and row counts.

    Notes
    -----
    Infomap labels default to ``location_cluster``. DBSCAN and custom labels
    default to ``location_id``.
    Each stop labeled as noise receives its own cluster label.
    """
    if isinstance(data, gpd.GeoDataFrame):
        raise NotImplementedError("GeoDataFrame location clustering is not implemented")
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    traj_cols_temp = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    user_col = traj_cols_temp['user_id']
    if (
        user_col in data.columns
        and data[user_col].nunique(dropna=False) > 1
    ):
        raise NotImplementedError("Multi-user location detection is not implemented")

    if method not in ('dbscan', 'infomap', 'custom'):
        raise NotImplementedError(
            f"detect_locations method '{method}' is not implemented"
        )
    if method == 'custom' and algorithm is None:
        raise ValueError("algorithm is required when method='custom'")
    # Infomap takes its options through algorithm_kwargs.
    if method != 'custom' and (
        algorithm is not None
        or (method == 'dbscan' and algorithm_kwargs is not None)
    ):
        raise ValueError(
            "algorithm and algorithm_kwargs require method='custom'"
        )
    return _detect_locations(
        data,
        epsilon=epsilon,
        min_pts=min_pts,
        return_locations=return_locations,
        method=method,
        algorithm=algorithm,
        algorithm_kwargs=algorithm_kwargs,
        traj_cols=traj_cols,
        **kwargs,
    )


def _summarize_locations(data, location_clusters, traj_cols=None, **kwargs):
    """Build center and extent geometries for assigned location IDs."""
    coord_key1, coord_key2, _ = loader._fallback_spatial_cols(
        data.columns, traj_cols, kwargs
    )
    traj_cols = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    location_col = location_clusters.name
    coords = data[
        [traj_cols[coord_key1], traj_cols[coord_key2]]
    ].to_numpy(dtype='float64')
    location_rows = pd.DataFrame(
        {
            location_col: location_clusters.to_numpy(),
            '_coord1': coords[:, 0],
            '_coord2': coords[:, 1],
        }
    )
    grouped_locations = location_rows.groupby(location_col, sort=True)
    center_values = grouped_locations[['_coord1', '_coord2']].mean()
    locations = gpd.GeoDataFrame(
        {
            location_col: center_values.index.to_numpy(),
            'n_stops': grouped_locations.size().to_numpy(),
        },
        geometry=gpd.points_from_xy(
            center_values['_coord1'], center_values['_coord2']
        ),
    ).rename_geometry('center')

    # The convex hull records the observed spatial extent of each location.
    point_locations = gpd.GeoDataFrame(
        {location_col: location_clusters.to_numpy()},
        geometry=gpd.points_from_xy(coords[:, 0], coords[:, 1]),
    )
    extents = point_locations.dissolve(by=location_col).geometry.convex_hull
    locations['extent'] = gpd.GeoSeries(
        extents.reindex(locations[location_col]).to_numpy(),
        index=locations.index,
    )

    return locations
