import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import circmean
from sklearn.metrics.pairwise import haversine_distances
import numpy as np
import datetime as dt
import itertools
import os
import nomad.io.base as loader
from nomad.constants import DEFAULT_SCHEMA, EARTH_RADIUS_METERS, SCHEMA_DTYPES
import h3
import warnings
from datetime import datetime, time, timedelta
from nomad.filters import to_timestamp
from joblib import Parallel, delayed
from tqdm import tqdm

def _diameter(coords, metric='euclidean', witness=False):
    """
    Calculate the diameter of a set of coordinates, defined as the maximum pairwise distance.
    
    Parameters
    ----------
    coords : numpy.ndarray
        Array of coordinates, where each row represents a point in space.
    metric : str, optional
        Distance metric to use. Supported metrics include 'euclidean' (default) 
        and 'haversine'. If 'haversine' is used, coordinates should be in degrees.
    witness : bool, default False
        Return the earliest endpoint of a maximum-diameter pair.
    
    Returns
    -------
    float or tuple
        The diameter, or the diameter and witness row offset.
    """
    if len(coords) < 2:
        return (0, None) if witness else 0
   
    if metric == 'haversine':
        radians = np.radians(coords)
        pairwise_dists = pdist(
            radians, metric=lambda u, v: _haversine_distance(u, v)
        )
    else:
        pairwise_dists = pdist(coords, metric=metric)

    diameter = np.max(pairwise_dists)
    if not witness:
        return diameter

    left, right = np.triu_indices(len(coords), k=1)
    diameter_pairs = np.flatnonzero(pairwise_dists == diameter)
    return diameter, min(left[diameter_pairs].min(), right[diameter_pairs].min())

def _medoid(coords, metric='euclidean'):
    """
    Calculate the medoid of a set of coordinates, defined as the point with the minimal 
    sum of distances to all other points.
    
    Parameters
    ----------
    coords : numpy.ndarray
        Array of coordinates, where each row represents a point in space.
    metric : str, optional
        Distance metric to use. Supported metrics include 'euclidean' (default) 
        and 'haversine'. If 'haversine' is used, coordinates should be in degrees.
    
    Returns
    -------
    numpy.ndarray
        The medoid of the coordinate set, represented as a single point. If there
        is only one point, returns that point.

    Notes
    -----
    Exact selection over unique coordinates, weighted by occurrence counts.
    Distance blocks bound working memory; time remains quadratic in the number
    of unique coordinates. Ties retain the earliest input point.
    """
    if len(coords) < 2:
        return coords[0]
    
    # Repeated coordinates contribute their frequency, not additional candidates.
    points, first, counts = np.unique(
        coords, axis=0, return_index=True, return_counts=True,
    )
    # Keep candidates in input order so ties resolve to the first occurrence.
    order = np.argsort(first)
    points, first, counts = points[order], first[order], counts[order]
    if metric == 'haversine':
        points = np.radians(points)

    # Blocks of about 2**20 float64 distances (8 MiB), at least one row each.
    block_size = max(1, 2**20 // len(points))
    sum_distances = np.empty(len(points))
    for start in range(0, len(points), block_size):
        block = points[start:start + block_size]
        if metric == 'haversine':
            # Angular distances suffice: the Earth-radius factor is constant.
            distances = haversine_distances(block, points)
        else:
            distances = cdist(block, points, metric=metric)
        sum_distances[start:start + len(block)] = distances @ counts
    return coords[first[np.argmin(sum_distances)]]

def _haversine_distance(coord1, coord2, radians=True):
    """
    Compute the haversine distance between two points on Earth.

    Parameters:
        coord1: [lat1, lon1] in radians
        coord2: [lat2, lon2] in radians
        radians: If True, input coordinates are in radians; if False, they are in degrees.

    Returns:
        Distance in meters.
    """
    if not radians:
        coord1 = np.radians(coord1)
        coord2 = np.radians(coord2)
    delta_lat = coord2[0] - coord1[0]
    delta_lon = coord2[1] - coord1[1]
    a = np.sin(delta_lat / 2.0) ** 2 + np.cos(coord1[0]) * np.cos(
        coord2[0]) * np.sin(delta_lon / 2.0) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return EARTH_RADIUS_METERS * c  # Distance in meters


def _pairwise_haversine(coords):
    """
    Compute the pairwise Haversine distances between a set of coordinates.
    
    Parameters
    ----------
    coords : numpy.ndarray
        Array of coordinates, where each row represents a point in [latitude, longitude] 
        in radians.
    
    Returns
    -------
    numpy.ndarray
        A symmetric 2D array where the element at [i, j] represents the Haversine 
        distance between the i-th and j-th points.
    """
    n = len(coords)
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            distances[i, j] = _haversine_distance(coords[i], coords[j])
            distances[j, i] = distances[i, j]
    return distances

    
def _update_medoid(c_j, coords_prev, sum_distances, metric='euclidean'):
    """Add one ping and return the medoid and updated distance sums in ping order."""
    if metric == 'haversine':
        distances = _haversine_distance(c_j, coords_prev.T, radians=False)
    else:
        distances = np.linalg.norm(coords_prev - c_j, axis=1)
    sum_distances = np.append(sum_distances + distances, distances.sum())
    i = np.argmin(sum_distances)
    return (c_j if i == len(coords_prev) else coords_prev[i]), sum_distances


def _update_diameter(c_j, coords_prev, D_prev, metric='euclidean', witness=False, witness_index=None):
    """
    Update the diameter of a set of coordinates when a new point is added.
    
    Parameters
    ----------
    c_j : numpy.ndarray
        The new point being added to the coordinate set.
    coords_prev : numpy.ndarray
        Array of existing coordinates, where each row represents a point.
    D_prev : float
        The previous diameter of the coordinate set, before adding the new point.
    metric : str, optional
        Distance metric to use. Supported metrics are 'euclidean' (default) and 'haversine'.
        If 'haversine' is used, coordinates should be in degrees.
    witness_index : int, optional
        Earliest endpoint of a previous maximum-diameter pair.
    witness : bool, default False
        Return the updated witness with the diameter.
    
    Returns
    -------
    float or tuple
        The updated diameter, or the diameter and witness row offset.
    """
    if metric == 'euclidean':
        X_prev = coords_prev[:, 0]
        Y_prev = coords_prev[:, 1]
        x_j, y_j = c_j[0], c_j[1]
        new_dists = np.sqrt((X_prev - x_j) ** 2 + (Y_prev - y_j) ** 2)

    elif metric == 'haversine':
        coords_prev = np.radians(coords_prev)
        c_j = np.radians(c_j)

        lat_j, lon_j = c_j[0], c_j[1]
        new_dists = np.array([
            _haversine_distance([lat_j, lon_j], [lat_i, lon_i])
            for lat_i, lon_i in coords_prev
        ])

    else:
        raise ValueError("metric must be 'euclidean' or 'haversine'")

    new_diameter = np.max(new_dists)
    D_i_jp1 = np.max([D_prev, new_diameter])

    if witness:
        new_witness = np.flatnonzero(new_dists == new_diameter).min()
        if witness_index is None or new_diameter > D_prev:
            witness_index = new_witness
        elif new_diameter == D_prev:
            witness_index = min(witness_index, new_witness)
        return D_i_jp1, witness_index

    return D_i_jp1

def _fallback_st_cols(col_names, traj_cols, kwargs):
    '''
    Helper function to decide whether to use latitude and longitude or x,y,
    as well as datetime vs timestamp in cases of ambiguity
    '''
    coord_key1, coord_key2, use_lon_lat = loader._fallback_spatial_cols(col_names, traj_cols, kwargs)
    t_key, use_datetime = loader._fallback_time_cols_dt(col_names, traj_cols, kwargs)
    return t_key, coord_key1, coord_key2, use_datetime, use_lon_lat


def applyParallel(
    groups,
    algorithm,
    algorithm_kwargs,
    reset_index=False,
    n_jobs=1,
    print_progress=False,
):
    """
    Apply a callable over grouped data, optionally in parallel.

    Parameters
    ----------
    groups : DataFrameGroupBy
        Grouped dataframe iterator (e.g. data.groupby(user_id)).
    algorithm : callable
        Function applied to each group DataFrame.
    algorithm_kwargs : dict
        Arguments passed unchanged to ``algorithm``.
    reset_index : bool, default False
        Reset each group DataFrame before calling ``algorithm``.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    Returns
    -------
    list
        List with one result per group.
    """
    group_frames = (
        group.reset_index(drop=True) if reset_index else group
        for _, group in groups
    )
    if print_progress:
        group_frames = tqdm(group_frames, desc="Processing users")

    if n_jobs == 1:
        if print_progress:
            return [algorithm(data=group, **algorithm_kwargs) for group in tqdm(group_frames, desc="Processing users")]
        return [algorithm(data=group, **algorithm_kwargs) for group in group_frames]

    group_frames = list(group_frames)
    if print_progress:
        return Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(algorithm)(data=group, **algorithm_kwargs) for group in tqdm(group_frames, desc="Processing users")
        )
    return Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(algorithm)(data=group, **algorithm_kwargs) for group in group_frames
    )

def summarize_stop(
    grouped_data,
    coord_agg='centroid',
    complete_output=False,
    keep_col_names=True,
    passthrough_cols=None,
    passthrough_agg=None,
    traj_cols=None,
    **kwargs,
):
    if "method" in kwargs:
        raise TypeError("Use coord_agg to select the stop coordinates.")
    if passthrough_cols is None:
        passthrough_cols = []
    if passthrough_agg is None:
        passthrough_agg = {}
    t_key, coord_key1, coord_key2, use_datetime, use_lon_lat = _fallback_st_cols(grouped_data.columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(grouped_data.columns, traj_cols, kwargs, warn=False)
    metric = 'haversine' if use_lon_lat else 'euclidean'    
    start_t_key = 'start_datetime' if use_datetime else 'start_timestamp'
    end_t_key = 'end_datetime' if use_datetime else 'end_timestamp'
    coords = grouped_data[[traj_cols[coord_key1], traj_cols[coord_key2]]].to_numpy()
    
    if not keep_col_names:
       traj_cols[coord_key1] = DEFAULT_SCHEMA[coord_key1]
       traj_cols[coord_key2] = DEFAULT_SCHEMA[coord_key2]
       # traj_cols[start_t_key] holds default or user provided value
    else:
        # use same time column key for start time
        # e.g. start time col in stops will be 'unix_timestamp' instead of default 'start_timestamp'
        traj_cols[start_t_key] = traj_cols[t_key]
    
    # Compute stop statistics
    # haversine helpers expect [lat, lon]; output keeps [lon, lat]
    distance_coords = coords[:, ::-1] if use_lon_lat else coords
    if coord_agg == 'centroid':
        center = np.mean(coords, axis=0)
        if use_lon_lat:
            center[0] = circmean(coords[:, 0], low=-180, high=180)
    elif coord_agg == 'medoid':
        center = _medoid(distance_coords, metric=metric)
        if use_lon_lat:
            center = center[::-1]
    else:
        raise ValueError(f"Unknown coord_agg: {coord_agg}")
    end_time = grouped_data[traj_cols[t_key]].iloc[-1]

    stop_attr = {} # the pandas series for the output
    stop_attr[traj_cols[coord_key1]] = center[0]
    stop_attr[traj_cols[coord_key2]] = center[1]
    stop_attr[traj_cols[start_t_key]]  = grouped_data[traj_cols[t_key]].iloc[0]

    if complete_output:
        if traj_cols['ha'] in grouped_data.columns:
            stop_attr[traj_cols['ha']] = grouped_data[traj_cols['ha']].mean()
        stop_attr['diameter'] = _diameter(distance_coords, metric=metric)
        stop_attr['n_pings'] = len(grouped_data)
        stop_attr[traj_cols[end_t_key]] = end_time
        
        time_diffs = grouped_data[traj_cols[t_key]].diff().dropna()
        # postprocessing can split a cluster down to a single ping, which has no gap to measure
        max_gap = time_diffs.max() if len(time_diffs) > 0 else (pd.Timedelta(0) if use_datetime else 0)

    if use_datetime:
        stop_attr['duration'] = int((end_time - stop_attr[traj_cols[start_t_key]]).total_seconds())//60
        if complete_output:
            stop_attr['max_gap'] = int(max_gap.total_seconds())//60
    else:
        stop_attr['duration'] = (end_time - stop_attr[traj_cols[start_t_key]])//60
        if complete_output:
            stop_attr['max_gap'] = max_gap//60

    # passthrough columns: e.g. location_id
    for col in passthrough_cols:
        if col in grouped_data.columns:
            stop_attr[col] = (
                grouped_data[col].agg(passthrough_agg[col])
                if col in passthrough_agg
                else grouped_data[col].iloc[0]
            )
    return pd.Series(stop_attr, dtype="object")


def summarize_stop_durations(data, labels, traj_cols=None, **kwargs):
    """Calculate whole elapsed minutes for each non-noise cluster.

    Parameters
    ----------
    data : pd.DataFrame
        Input trajectory.
    labels : pd.Series
        Cluster labels aligned with the trajectory index; negative labels are noise.
    traj_cols : dict, optional
        Canonical-to-actual column mapping.
    **kwargs
        Additional column mappings.

    Returns
    -------
    pd.Series
        Duration in whole minutes, indexed by cluster ID and named
        ``duration``. Only timestamps are needed; no spatial statistics are calculated.
    """
    t_key, use_datetime = loader._fallback_time_cols_dt(data.columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    spans = data.loc[labels >= 0, traj_cols[t_key]].groupby(
        labels, sort=False
    ).agg(['min', 'max'])
    durations = spans['max'] - spans['min']
    if use_datetime:
        durations = durations // pd.Timedelta(minutes=1)
    else:
        durations = durations // 60
    return durations.rename('duration')


def summarize_stops(
    data,
    labels,
    complete_output=False,
    dur_min=None,
    passthrough_cols=None,
    passthrough_agg=None,
    keep_col_names=True,
    traj_cols=None,
    *,
    coord_agg='centroid',
    **kwargs,
):
    """
    Summarize non-noise point labels into one row per stop.

    Parameters
    ----------
    data : pd.DataFrame
        Input trajectory.
    labels : pd.Series
        Cluster label for each trajectory row, with ``-1`` denoting noise.
    complete_output : bool
        Whether to include extended stop statistics. ``max_gap`` measures the
        longest gap between consecutive pings assigned to the stop.
    dur_min : number, optional
        Minimum summarized stop duration to retain.
    passthrough_cols : list, optional
        Columns copied into each stop summary. The first value is used by default.
    passthrough_agg : dict, optional
        Pandas-compatible aggregation function for each passthrough column that
        should not use its first value.
    keep_col_names : bool
        Whether to retain input coordinate and time column names.
    traj_cols : dict, optional
        Canonical-to-actual column mapping.
    coord_agg : {'centroid', 'medoid'}, default 'centroid'
        The medoid is the observed ping with the smallest total distance to
        the other pings in the stop. The centroid is the coordinate-wise mean
        of all pings in the stop, using a circular mean for longitude.
    **kwargs
        Additional column mappings.

    Returns
    -------
    pd.DataFrame
        One row per non-noise cluster.
    """
    if "method" in kwargs:
        raise TypeError("Use coord_agg to select the stop coordinates.")
    if coord_agg not in ('medoid', 'centroid'):
        raise ValueError(f"Unknown coord_agg: {coord_agg}")
    if passthrough_cols is None:
        passthrough_cols = []

    empty_stops = _get_empty_stop_df(
        data,
        complete_output,
        passthrough_cols,
        traj_cols,
        keep_col_names,
        is_grid_based=False,
        **kwargs,
    )

    # Already aligned labels can be assigned by position, including duplicate indexes.
    merged = (
        data.assign(cluster=labels.array)
        if labels.index.equals(data.index)
        else data.join(labels)
    )
    merged = merged[merged.cluster != -1]
    if merged.empty:
        return empty_stops

    stops = merged.groupby('cluster', as_index=False, sort=False).apply(
        lambda group: summarize_stop(
            group,
            coord_agg=coord_agg,
            complete_output=complete_output,
            traj_cols=traj_cols,
            keep_col_names=keep_col_names,
            passthrough_cols=passthrough_cols,
            passthrough_agg=passthrough_agg,
            **kwargs,
        ),
        include_groups=False,
    ).reset_index(drop=True)
    if dur_min is not None:
        stops = stops.loc[stops['duration'] >= dur_min]
    return _cast_to_stop_schema(stops, empty_stops)

def summarize_stop_grid(
    grouped_data,
    complete_output=False,
    keep_col_names=True,
    passthrough_cols=None,
    traj_cols=None,
    **kwargs
):
    """
    Summarize index/grid‐based stop clusters (location_id only).

    Parameters
    ----------
    grouped_data : pd.DataFrame or gpd.GeoDataFrame
        All pings sharing the same location_id.
    complete_output : bool
        If True, include n_pings, duration, and max_gap.
    keep_col_names : bool
        If False, output start_/end_ keys are DEFAULT_SCHEMA ones;
        if True, they use the user's time‐column name.
    passthrough_cols : list[str], optional
        Additional columns (e.g. 'user_id') to carry through.
    traj_cols : dict, optional
        Column‐name overrides.

    Returns
    -------
    pd.Series
        One‐row summary with:
          - start_[timestamp|datetime],
          - end_[timestamp|datetime] (if complete_output),
          - duration, n_pings, max_gap (if complete_output),
          - location_id, geometry (if present), plus passthrough_cols.
    """
    if passthrough_cols is None:
        passthrough_cols = []

    # 1) pick time key
    t_key, use_datetime = loader._fallback_time_cols_dt(grouped_data.columns, traj_cols, kwargs)

    # 2) parse full mapping
    traj_cols = loader._parse_traj_cols(grouped_data.columns, traj_cols, kwargs, warn=False)

    # 3) decide output key names
    start_t_key = 'start_datetime' if use_datetime else 'start_timestamp'
    end_t_key   = 'end_datetime'   if use_datetime else 'end_timestamp'

    if keep_col_names:
        traj_cols[start_t_key] = traj_cols[t_key]
        traj_cols[end_t_key]   = traj_cols.get(end_t_key, end_t_key)
    else:
        traj_cols[start_t_key] = start_t_key
        traj_cols[end_t_key]   = end_t_key

    # 4) time bounds
    times      = grouped_data[traj_cols[t_key]]
    start_ts   = times.iloc[0]
    end_ts     = times.iloc[-1]
    out = {
        traj_cols[start_t_key]: start_ts,
    }
    
    # Always include duration (consistent with other algorithms)
    out['duration'] = (
        (end_ts - start_ts).total_seconds()//60
        if use_datetime else
        (end_ts - start_ts)//60
    )

    if complete_output:
        out[traj_cols[end_t_key]] = end_ts
        out['n_pings']    = len(grouped_data)
        diffs = times.diff().dropna()
        max_gap = (
            int(diffs.max().total_seconds()//60)
            if use_datetime else
            int(diffs.max()//60) if len(diffs) else 0
        )
        out['max_gap']    = max_gap


    # 5) always pass through location_id & geometry & any others
    to_pass = set(passthrough_cols)
    loc_col = traj_cols['location_id']
    to_pass.add(loc_col)
    if 'geometry' in grouped_data.columns:
        to_pass.add('geometry')

    for c in to_pass:
        if c in grouped_data.columns:
            out[c] = grouped_data[c].iloc[0]

    return pd.Series(out, dtype='object')

def _get_empty_aux_df(time_col=None, return_cores=False, return_anchors=False):
    """
    Build the empty output of a stop detection labeling algorithm.

    Parameters
    ----------
    time_col : pd.Series, optional
        Time column the auxiliary times are aligned to. Needed for auxiliary output.
    return_cores : bool
        Whether to include the core metadata of density-based algorithms.
    return_anchors : bool
        Whether to include Lachesis diameter-witness metadata.

    Returns
    -------
    pd.Series or pd.DataFrame
        Empty cluster labels, with auxiliary columns when requested.
    """
    cluster = pd.Series(dtype='int64', name='cluster')
    if not (return_cores or return_anchors):
        return cluster

    # unix timestamps widen so that noise points can hold a missing time
    time_dtype = 'Int64' if pd.api.types.is_integer_dtype(time_col) else time_col.dtype

    output = {'cluster': cluster}
    if return_cores:
        output['core'] = pd.Series(dtype='int64')
        output['promotion_time'] = pd.Series(dtype=time_dtype)
    if return_anchors:
        output['anchor_time'] = pd.Series(dtype=time_dtype)

    return pd.DataFrame(output)

def _get_empty_stop_df(data, complete_output, passthrough_cols, traj_cols, keep_col_names, is_grid_based=False, **kwargs):
    """
    Build the empty stop table declaring the columns, their order and their dtypes.

    Both the summarized and the no-cluster paths are built from this, so the two
    cannot disagree.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Source trajectory, supplying the time dtype and the passthrough dtypes.
    complete_output : bool
        Whether extended stop statistics are included.
    passthrough_cols : list
        Additional columns to pass through to stop summary.
    traj_cols : dict
        Column mapping dictionary.
    keep_col_names : bool
        Whether to keep original coordinate and time column names.
    is_grid_based : bool, optional
        Whether this is for grid-based summarization.
    **kwargs
        Additional column mappings.

    Returns
    -------
    pd.DataFrame
        Empty stop table with schema-aligned dtypes.
    """
    if passthrough_cols is None:
        passthrough_cols = []

    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)

    if is_grid_based:
        t_key, use_datetime = loader._fallback_time_cols_dt(data.columns, traj_cols, kwargs)
    else:
        t_key, coord_key1, coord_key2, use_datetime, _ = _fallback_st_cols(data.columns, traj_cols, kwargs)

    start_t_key = 'start_datetime' if use_datetime else 'start_timestamp'
    end_t_key = 'end_datetime' if use_datetime else 'end_timestamp'

    if keep_col_names:
        traj_cols_temp[start_t_key] = traj_cols_temp[t_key]
    elif not is_grid_based:
        traj_cols_temp[coord_key1] = DEFAULT_SCHEMA[coord_key1]
        traj_cols_temp[coord_key2] = DEFAULT_SCHEMA[coord_key2]

    # start and end times mirror the input column, so a timezone survives summarization
    time_dtype = data[traj_cols_temp[t_key]].dtype if use_datetime else SCHEMA_DTYPES[start_t_key]

    # the per-ping cluster label, kept so stops can be reconciled with labeled pings
    schema = {'cluster': SCHEMA_DTYPES['label']}

    if not is_grid_based:
        schema[traj_cols_temp[coord_key1]] = SCHEMA_DTYPES[coord_key1]
        schema[traj_cols_temp[coord_key2]] = SCHEMA_DTYPES[coord_key2]

    schema[traj_cols_temp[start_t_key]] = time_dtype

    if is_grid_based:
        schema['duration'] = SCHEMA_DTYPES['duration']
        if complete_output:
            schema[traj_cols_temp[end_t_key]] = time_dtype
            schema['n_pings'] = SCHEMA_DTYPES['n_pings']
            schema['max_gap'] = SCHEMA_DTYPES['max_gap']
        loc_col = traj_cols_temp['location_id']
        schema[loc_col] = data[loc_col].dtype if loc_col in data.columns else SCHEMA_DTYPES['location_id']
        if 'geometry' in data.columns:
            schema['geometry'] = 'object'
    else:
        if complete_output:
            if traj_cols_temp['ha'] in data.columns:
                schema[traj_cols_temp['ha']] = SCHEMA_DTYPES['ha']
            schema['diameter'] = SCHEMA_DTYPES['diameter']
            schema['n_pings'] = SCHEMA_DTYPES['n_pings']
            schema[traj_cols_temp[end_t_key]] = time_dtype
        schema['duration'] = SCHEMA_DTYPES['duration']
        if complete_output:
            schema['max_gap'] = SCHEMA_DTYPES['max_gap']

    for col in passthrough_cols:
        if col in data.columns and col not in schema:
            schema[col] = data[col].dtype

    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in schema.items()})


def _cast_to_stop_schema(stops, empty_stops):
    """Order and cast a summarized stop table to the schema of its empty counterpart."""
    for col, dtype in empty_stops.dtypes.items():
        # summarize_stop returns object Series, and diameters and gaps arrive as floats
        stops[col] = (
            pd.to_numeric(stops[col]).round().astype(dtype)
            if dtype == 'Int64'
            else stops[col].astype(dtype)
        )

    extra_cols = [col for col in stops.columns if col not in empty_stops.columns]
    return stops[list(empty_stops.columns) + extra_cols]


def has_overlapping_stops(stop_data, traj_cols=None, **kwargs):
    """
    Return True when any stop interval overlaps with the previous interval.

    Intervals are interpreted from start/end columns when available, otherwise
    end times are reconstructed from duration in minutes.
    """
    if len(stop_data) < 2:
        return False

    t_key, use_datetime = loader._fallback_time_cols_dt(stop_data.columns, traj_cols, kwargs)
    end_t_key = 'end_datetime' if use_datetime else 'end_timestamp'

    traj_cols = loader._parse_traj_cols(stop_data.columns, traj_cols, kwargs, warn=False)
    end_col_present = loader._has_end_cols(stop_data.columns, traj_cols)
    duration_col_present = loader._has_duration_cols(stop_data.columns, traj_cols)
    if not (end_col_present or duration_col_present):
        raise ValueError("Missing required (end or duration) temporal columns for stop_table dataframe.")

    starts = stop_data[traj_cols[t_key]]
    if end_col_present:
        ends = stop_data[traj_cols[end_t_key]]
    else:
        dur_mins = stop_data[traj_cols['duration']]
        if use_datetime:
            ends = starts + pd.to_timedelta(dur_mins, unit='m')
        else:
            ends = starts + dur_mins * 60

    intervals = pd.DataFrame({"_start": starts, "_end": ends}).sort_values("_start", kind="mergesort")
    prev_end = intervals["_end"].shift(1)
    overlap_mask = (intervals["_start"] < prev_end).iloc[1:]
    return bool(overlap_mask.fillna(False).any())

def pad_short_stops(stop_data, pad=5, dur_min=None, traj_cols = None, **kwargs):
    """
    Helper that pads stops shorter or equal than dur_min minutes 
    extending the duration by pad minutes, but avoiding overlap. 
    stop_data must be sorted chronologically and not overlap.
    """
    stop_data = stop_data.copy()
    if not dur_min:
        dur_min = pad
    pad = max(pad, dur_min, 1) # we never shorten a stop
    
    t_key, use_datetime = loader._fallback_time_cols_dt(stop_data.columns, traj_cols, kwargs)
    end_t_key = 'end_datetime' if use_datetime else 'end_timestamp'

    # Load default col names
    traj_cols = loader._parse_traj_cols(stop_data.columns, traj_cols, kwargs)    
    # check is diary table
    end_col_present = loader._has_end_cols(stop_data.columns, traj_cols)
    duration_col_present = loader._has_duration_cols(stop_data.columns, traj_cols)
    if not (end_col_present or duration_col_present):
        raise ValueError("Missing required (end or duration) temporal columns for stop_table dataframe.")

    # to compute time differences
    ts = to_timestamp(stop_data[traj_cols[t_key]]) if use_datetime else stop_data[traj_cols[t_key]]
    next_ts = ts.shift(-1, fill_value=ts.iloc[-1]+3*pad*60)

    if not duration_col_present:
        if use_datetime:
            stop_data[traj_cols['duration']] = int((stop_data[traj_cols[end_t_key]] - stop_data[traj_cols[t_key]]).total_seconds())//60
        else:
            stop_data[traj_cols['duration']] = (stop_data[traj_cols[end_t_key]] - stop_data[traj_cols[t_key]])//60
    
    new_duration = np.minimum((next_ts - ts)//(2*60), pad)
    mask = (stop_data[traj_cols['duration']] <= dur_min)
    stop_data[traj_cols['duration']] = np.maximum(new_duration*mask, stop_data[traj_cols['duration']])

    # fix end column
    if end_col_present:
        if use_datetime:
            stop_data[traj_cols[end_t_key]] = np.maximum(stop_data[traj_cols[end_t_key]],
                                                         stop_data[traj_cols[t_key]] + pd.to_timedelta(stop_data[traj_cols['duration']]*60, unit='s'))
        else:
            stop_data[traj_cols[end_t_key]] = np.maximum(stop_data[traj_cols[end_t_key]],
                                                         stop_data[traj_cols[t_key]] + stop_data[traj_cols['duration']]*60)   
    return stop_data

def explode_stops(stops, agg_freq="d", start_col="start_datetime", end_col="end_datetime", use_datetime=True):
    """
    Explode each stop into one row per time bucket (day or week) based on agg_freq.

    Parameters
    ----------
    stops : pd.DataFrame
    agg_freq : str
        "d" for daily, "w" for weekly.
    start_col, end_col : str
        Column names for start and end times.
    use_datetime : bool
        If False, converts start/end columns from unix seconds to datetime.

    Returns
    -------
    pd.DataFrame
        Exploded table with updated start/end/duration per bucket.
    """
    stops = stops.copy()
    stops.drop(columns=["n_pings", "diameter", "max_gap", "identifier"], errors="ignore", inplace=True)

    # Convert to datetime if needed
    if not use_datetime:
        stops[start_col] = pd.to_datetime(stops[start_col], unit='s')
        stops[end_col] = pd.to_datetime(stops[end_col], unit='s')

    if agg_freq.lower() == "d":
        # Daily buckets
        stops["_bucket_start"] = stops.apply(
            lambda r: [
                pd.Timestamp(datetime.combine(d, time(0)), tz=r[start_col].tzinfo)
                for d in pd.date_range(r[start_col].date(), r[end_col].date(), freq="D")
                if pd.Timestamp(datetime.combine(d, time(0)), tz=r[start_col].tzinfo) < r[end_col]
            ],
            axis=1,
        )
        stops = stops.explode("_bucket_start", ignore_index=True)
        stops["_bucket_end"] = stops["_bucket_start"] + timedelta(days=1)
    elif agg_freq.lower() == "w":
        # Weekly buckets (start on Monday)
        stops["_bucket_start"] = stops.apply(
            lambda r: [
                pd.Timestamp(d, tz=r[start_col].tzinfo)
                for d in pd.date_range(
                    r[start_col].date() - timedelta(days=r[start_col].weekday()),
                    r[end_col].date(),
                    freq="W-MON"
                )
                if pd.Timestamp(d, tz=r[start_col].tzinfo) < r[end_col]
            ],
            axis=1,
        )
        stops = stops.explode("_bucket_start", ignore_index=True)
        stops["_bucket_end"] = stops["_bucket_start"] + timedelta(days=7)
    else:
        raise ValueError("agg_freq must be 'd' (day) or 'w' (week)")

    # Clip the stop to the bucket interval
    stops[start_col] = stops[[start_col, "_bucket_start"]].max(axis=1)
    stops[end_col] = stops[[end_col, "_bucket_end"]].min(axis=1)
    stops["duration"] = (
        (stops[end_col] - stops[start_col]).dt.total_seconds() // 60
    ).astype(int)

    return stops[stops["duration"] > 0].drop(columns=["_bucket_start", "_bucket_end"])
