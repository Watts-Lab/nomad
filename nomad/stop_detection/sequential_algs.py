
import geopandas as gpd
import numpy as np
import pandas as pd
import nomad.io.base as loader
from nomad.filters import to_timestamp
from nomad.stop_detection.postprocessing import _merge_stops_from_agg
from nomad.stop_detection import utils
from nomad.stop_detection.utils import _haversine_distance
from nomad.visit_attribution.visit_attribution import _detect_locations


def detect_stops_labels(
    data,
    delta_roam=100,
    dt_max=15,
    dur_min=5,
    method='sliding',
    traj_cols=None,
    max_distance_threshold=None,
    **kwargs
):
    """
    Scan a trajectory and assign each ping a stop label or -1 for noise.

    Uses a sliding window approach where points are grouped into stops based on:
    - Spatial constraint: each ping within delta_roam of the candidate stop's "anchor point"
    - Temporal constraint: no gaps > `dt_max` between consecutive pings
    - Duration constraint: total duration >= dur_min,

    with possible tolerance to noise in the spatial constraint to prevent unwanted splitting, controlled by the argument `max_distance_threshold`.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float, default 100
        Maximum distance threshold in meters (for haversine) or map units (for euclidean).
    dt_max : float, default 15
        Maximum allowed gap in minutes between consecutive pings in a stop (including skipped pings).
    dur_min : float, default 5
        Minimum duration in minutes for a valid stop.
    method : str, default 'sliding'
        Anchor for both distance thresholds. 'sliding' uses the first ping,
        'centroid' the mean of accepted pings, and 'medoid' the accepted ping
        with the smallest sum of distances to the others.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    max_distance_threshold : float, optional
        Skip pings farther than ``delta_roam`` from the anchor point but
        within this distance, without updating the anchor point. If None, the first ping beyond
        ``delta_roam`` ends the candidate stop.
    **kwargs
        Passed along to column detection helper.
        
    Returns
    -------
    pd.Series
        Cluster labels.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")
    
    # Get column mappings
    t_key, coord_key1, coord_key2, use_datetime, use_lon_lat = utils._fallback_st_cols(
        data.columns, traj_cols, kwargs
    )
    traj_cols = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    
    # Validate spatial and temporal columns
    loader._has_spatial_cols(data.columns, traj_cols)
    loader._has_time_cols(data.columns, traj_cols)

    if data.empty:
        return utils._get_empty_aux_df()
    if method not in {"sliding", "centroid", "medoid"}:
        raise ValueError(f"Unknown method: {method}")

    # Extract coordinates and time
    coords = data[[traj_cols[coord_key1], traj_cols[coord_key2]]].to_numpy(dtype='float64')
    if use_lon_lat:
        coords = coords[:, ::-1]  # haversine helpers expect [lat, lon]
    times = (to_timestamp(data[traj_cols[t_key]]) if use_datetime else data[traj_cols[t_key]]).to_numpy()
    
    metric = 'haversine' if use_lon_lat else 'euclidean'

    # Initialize all labels as noise (-1)
    n = len(data)
    labels = np.full(n, -1, dtype=int)
    cluster_id = 0
    
    i = 0
    while i < n:
        j = i + 1
        anchor_coords = coords[i]
        start_time = times[i]
        k = 0  # counter of skipped pings
        if method == 'medoid':
            accepted = [i]
            sum_distances = np.zeros(1)
        
        # Slide window forward
        while j < n:
            # Check for temporal gap
            time_gap = times[j] - times[j - 1]
            if time_gap > dt_max * 60:
                break

            if use_lon_lat:
                dist = _haversine_distance(anchor_coords, coords[j], radians=False)
            else:
                dist = np.linalg.norm(coords[j] - anchor_coords)
            
            # Check if moved beyond distance threshold
            if dist > delta_roam:
                if max_distance_threshold is not None and dist <= max_distance_threshold:
                    labels[j] = -2  # Skipped only for this candidate
                    k += 1
                    j += 1
                    continue
                break

            if method == 'centroid':
                anchor_coords = ((j - i - k) * anchor_coords + coords[j]) / (j - i - k + 1)
            elif method == 'medoid':
                anchor_coords, sum_distances = utils._update_medoid(
                    coords[j], coords[accepted], sum_distances, metric=metric
                )
                accepted.append(j)

            j += 1

        # Reconsider trailing noise without removing gaps inside the stop.
        while labels[j - 1] == -2:
            j -= 1
            labels[j] = -1

        time_spent = times[j - 1] - start_time
        if time_spent >= dur_min * 60:
            if k:
                labels[i:j] = np.where(labels[i:j] == -2, -1, cluster_id)
            else:
                labels[i:j] = cluster_id
            cluster_id += 1
            i = j
        else:
            if k:
                labels[i:j] = -1
            i += 1
    
    return pd.Series(labels, index=data.index, name='cluster')


def detect_stops(
    data,
    delta_roam=100,
    dt_max=15,
    dur_min=5,
    method='sliding',
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    max_distance_threshold=None,
    **kwargs
):
    """
    Detect stops using a sliding window and return one row per stop.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float, default 100
        Maximum distance threshold in meters (for haversine) or map units (for euclidean).
    dt_max : float, default 15
        Maximum allowed gap in minutes between consecutive pings in a stop (including skipped pings).
    dur_min : float, default 5
        Minimum duration in minutes for a valid stop.
    method : str, default 'sliding'
        Anchor for both distance thresholds. 'sliding' uses the first ping,
        'centroid' the mean of accepted pings, and 'medoid' the accepted ping
        with the smallest sum of distances to the others.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    max_distance_threshold : float, optional
        Skip pings farther than ``delta_roam`` from the anchor point but
        within this distance, without updating the anchor point. If None, the first ping beyond
        ``delta_roam`` ends the candidate stop.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.DataFrame
        Stop table with one row per detected stop.

    Raises
    ------
    ValueError if multiple users found; use detect_stops_per_user instead.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if 'user_id' in traj_cols_temp and traj_cols_temp['user_id'] in data.columns:
        uid_col = data[traj_cols_temp['user_id']]
        arr = uid_col.values
        if len(arr) > 0:
            first = arr[0]
            if any(x != first for x in arr[1:]):
                raise ValueError("Multi-user data? Use detect_stops_per_user instead.")
            if traj_cols_temp['user_id'] not in passthrough_cols:
                passthrough_cols = passthrough_cols + [traj_cols_temp['user_id']]
    labels = detect_stops_labels(
        data=data,
        delta_roam=delta_roam,
        dt_max=dt_max,
        dur_min=dur_min,
        method=method,
        max_distance_threshold=max_distance_threshold,
        traj_cols=traj_cols,
        **kwargs
    )
    return utils.summarize_stops(
        data,
        labels,
        complete_output=complete_output,
        passthrough_cols=passthrough_cols,
        keep_col_names=keep_col_names,
        traj_cols=traj_cols,
        **kwargs,
    )


def detect_stops_per_user(
    data,
    delta_roam=100,
    dt_max=15,
    dur_min=5,
    method='sliding',
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    max_distance_threshold=None,
    **kwargs
):
    """
    Run :func:`detect_stops` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float, default 100
        Maximum distance threshold in meters (for haversine) or map units (for euclidean).
    dt_max : float, default 15
        Maximum allowed gap in minutes between consecutive pings in a stop (including skipped pings).
    dur_min : float, default 5
        Minimum duration in minutes for a valid stop.
    method : str, default 'sliding'
        Anchor for both distance thresholds. 'sliding' uses the first ping,
        'centroid' the mean of accepted pings, and 'medoid' the accepted ping
        with the smallest sum of distances to the others.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop. The user identifier is retained
        automatically.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    max_distance_threshold : float, optional
        Skip pings farther than ``delta_roam`` from the anchor point but
        within this distance, without updating the anchor point. If None, the first ping beyond
        ``delta_roam`` ends the candidate stop.
    **kwargs
        Additional arguments passed to :func:`detect_stops`, including column mappings.

    Returns
    -------
    pd.DataFrame
        Concatenated stop table with stops from all users. The user identifier
        is retained, and the row index is reset.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("detect_stops_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']
    
    pt_cols = passthrough_cols if uid in passthrough_cols else passthrough_cols + [uid]
    
    grouped = data.groupby(uid, sort=False, as_index=False)
    results = utils.applyParallel(
        grouped,
        detect_stops,
        {
            "delta_roam": delta_roam,
            "dt_max": dt_max,
            "dur_min": dur_min,
            "method": method,
            "max_distance_threshold": max_distance_threshold,
            "complete_output": complete_output,
            "passthrough_cols": pt_cols,
            "keep_col_names": keep_col_names,
            "traj_cols": traj_cols,
            **kwargs,
        },
        reset_index=True,
        n_jobs=n_jobs,
        print_progress=print_progress
    )
    
    return pd.concat(results, ignore_index=True)


def detect_stops_labels_per_user(
    data,
    delta_roam=100,
    dt_max=15,
    dur_min=5,
    method='sliding',
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    max_distance_threshold=None,
    **kwargs
):
    """
    Run :func:`detect_stops_labels` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float, default 100
        Maximum distance threshold in meters (for haversine) or map units (for euclidean).
    dt_max : float, default 15
        Maximum allowed gap in minutes between consecutive pings in a stop (including skipped pings).
    dur_min : float, default 5
        Minimum duration in minutes for a valid stop.
    method : str, default 'sliding'
        Anchor for both distance thresholds. 'sliding' uses the first ping,
        'centroid' the mean of accepted pings, and 'medoid' the accepted ping
        with the smallest sum of distances to the others.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    max_distance_threshold : float, optional
        Skip pings farther than ``delta_roam`` from the anchor point but
        within this distance, without updating the anchor point. If None, the first ping beyond
        ``delta_roam`` ends the candidate stop.
    **kwargs
        Additional arguments passed to :func:`detect_stops_labels`, including column mappings.

    Returns
    -------
    pd.Series
        Cluster labels aligned with data.index. Labels are local to each user;
        noise pings have label -1.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("detect_stops_labels_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']

    grouped = data.groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        detect_stops_labels,
        {
            "delta_roam": delta_roam,
            "dt_max": dt_max,
            "dur_min": dur_min,
            "method": method,
            "max_distance_threshold": max_distance_threshold,
            "traj_cols": traj_cols,
            **kwargs,
        },
        n_jobs=n_jobs,
        print_progress=print_progress,
    )

    return pd.concat(results).reindex(data.index)
########        Lachesis          ########
##########################################

def lachesis_labels(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    postprocessing=None,
    eps=None,
    min_pts=2,
    return_anchors=False,
    traj_cols=None,
    **kwargs
):
    """
    Scan a trajectory and assign each ping to a stop‐cluster index or -1 for noise.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float
        Maximum spatial diameter for a stop, in projected units or meters
        for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    return_anchors : bool, default False
        Return the earliest endpoint of each accepted prefix's maximum-diameter
        pair as ``anchor_time``.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.Series or pd.DataFrame
        Labels, or labels with aligned diameter-witness ``anchor_time``.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")

    if postprocessing is not None:
        if postprocessing != 'dbscan':
            raise NotImplementedError(
                f"Lachesis postprocessing method '{postprocessing}' is not implemented"
            )
        if eps is None:
            raise ValueError("eps is required when postprocessing='dbscan'")
        if min_pts is None:
            raise ValueError("min_pts is required when postprocessing='dbscan'")

    t_key, coord_key1, coord_key2, use_datetime, use_lon_lat = utils._fallback_st_cols(data.columns, traj_cols, kwargs)        
    traj_cols = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    user_col = traj_cols['user_id']
    if user_col in data.columns and data[user_col].nunique(dropna=False) > 1:
        raise ValueError(
            "Multi-user data? Use lachesis_labels_per_user instead."
        )

    # Tests to check for spatial and temporal columns
    loader._has_spatial_cols(data.columns, traj_cols)
    loader._has_time_cols(data.columns, traj_cols)

    if data.empty:
        return utils._get_empty_aux_df(
            data[traj_cols[t_key]], return_anchors=return_anchors
        )

    metric = 'haversine' if use_lon_lat else 'euclidean'    
    coords = data[[traj_cols[coord_key1], traj_cols[coord_key2]]].to_numpy(dtype='float64')
    if use_lon_lat:
        coords = coords[:, ::-1]  # haversine helpers expect [lat, lon]
    
    # Parse if necessary
    times = (to_timestamp(data[traj_cols[t_key]]) if use_datetime else data[traj_cols[t_key]]).to_numpy()

    i = 0
    n = len(data)
    
    # all cluster labels initialized as noise
    labels = np.full(n, -1, dtype=int)
    if return_anchors:
        anchor_times = pd.Series(
            index=data.index,
            dtype=data[traj_cols[t_key]].dtype if use_datetime else 'Int64',
        )
    cluster_id = 0
    while i < n - 1:
        t_i = times[i]
        j_star = next((j for j in range(i, n) if (times[j] - t_i) >= dur_min * 60), -1)
        if j_star == -1:
            break

        d_start = utils._diameter(coords[i:j_star + 1], metric=metric)
        time_diffs = np.diff(times[i:j_star + 1])
        if (time_diffs > dt_max * 60).any() or d_start > delta_roam:
            i += 1
            continue

        j_final = j_star
        for j in range(j_star + 1, n):
            d_update = utils._update_diameter(coords[j], coords[i:j], d_start, metric=metric)
            cc_diff = times[j] - times[j - 1]
            if d_update > delta_roam or cc_diff > dt_max * 60:
                j_final = j - 1
                break
            d_start = d_update
        else:
            j_final = n - 1

        duration = (times[j_final] - times[i]) // 60
        if duration >= dur_min:
            labels[i : j_final + 1] = cluster_id
            if return_anchors:
                diameter, witness = utils._diameter(
                    coords[i:i + 1], metric=metric, witness=True
                )
                for anchor_index in range(i + 1, j_final + 1):
                    diameter, witness = utils._update_diameter(
                        coords[anchor_index],
                        coords[i:anchor_index],
                        diameter,
                        metric=metric,
                        witness=True,
                        witness_index=witness,
                    )
                    anchor_times.iloc[anchor_index] = data[traj_cols[t_key]].iloc[i + witness]
            cluster_id += 1

        i = j_final + 1

    result = pd.Series(labels, index=data.index, name='cluster')
    if postprocessing is not None:
        stop_table = utils.summarize_stops(
            data,
            result,
            complete_output=True,
            traj_cols=traj_cols,
        )

        stop_table[traj_cols['location_cluster']] = _detect_locations(
            stop_table,
            epsilon=eps,
            min_pts=min_pts,
            traj_cols=traj_cols,
        )
        relabeling = _merge_stops_from_agg(
            stop_table,
            traj_cols=traj_cols,
            t_key=t_key,
            use_datetime=use_datetime,
            time_thresh=dt_max,
            return_relabeling=True,
            merge_col=traj_cols['location_cluster'],
        )
        relabeling.loc[-1] = -1
        result = result.map(relabeling)

    if return_anchors:
        return pd.DataFrame({"cluster": result, "anchor_time": anchor_times})
    return result


def lachesis(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    postprocessing=None,
    eps=None,
    min_pts=2,
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    **kwargs
):
    """
    Sequential stop detection with diameter stopping criterion

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float
        Maximum spatial diameter for a stop, in projected units or meters
        for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.DataFrame
        One row per detected stop.

    Raises
    ------
    ValueError if multiple users found; use lachesis_per_user instead.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    user_col = traj_cols_temp['user_id']
    if (
        not data.empty
        and user_col in data.columns
        and user_col not in passthrough_cols
    ):
        passthrough_cols = passthrough_cols + [user_col]
    labels = lachesis_labels(
        data=data,
        delta_roam=delta_roam,
        dur_min=dur_min,
        dt_max=dt_max,
        postprocessing=postprocessing,
        eps=eps,
        min_pts=min_pts,
        traj_cols=traj_cols,
        **kwargs
    )
    return utils.summarize_stops(
        data,
        labels,
        complete_output=complete_output,
        passthrough_cols=passthrough_cols,
        keep_col_names=keep_col_names,
        traj_cols=traj_cols,
        **kwargs,
    )


def lachesis_per_user(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    postprocessing=None,
    eps=None,
    min_pts=2,
    complete_output=False,
    passthrough_cols=None,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`lachesis` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float
        Maximum spatial diameter for a stop, in projected units or meters
        for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop. The user identifier is retained
        automatically.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`lachesis`, including column mappings.

    Returns
    -------
    pd.DataFrame
        Concatenated stop table with stops from all users. The user identifier
        is retained, and the row index is reset.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("lachesis_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']
    
    pt_cols = passthrough_cols if uid in passthrough_cols else passthrough_cols + [uid]
    
    grouped = data.groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        lachesis,
        {
            "delta_roam": delta_roam,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "postprocessing": postprocessing,
            "eps": eps,
            "min_pts": min_pts,
            "complete_output": complete_output,
            "passthrough_cols": pt_cols,
            "traj_cols": traj_cols,
            **kwargs,
        },
        reset_index=True,
        n_jobs=n_jobs,
        print_progress=print_progress
    )
    
    return pd.concat(results, ignore_index=True)


def lachesis_labels_per_user(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    postprocessing=None,
    eps=None,
    min_pts=2,
    return_anchors=False,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`lachesis_labels` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float
        Maximum spatial diameter for a stop, in projected units or meters
        for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    return_anchors : bool, default False
        Return the earliest endpoint of each accepted prefix's maximum-diameter
        pair as ``anchor_time``.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`lachesis_labels`, including column mappings.

    Returns
    -------
    pd.Series or pd.DataFrame
        Cluster labels aligned with data.index. Labels are local to each user;
        noise pings have label -1.
        If return_anchors=True, include an anchor_time column.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("lachesis_labels_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']

    grouped = data.groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        lachesis_labels,
        {
            "delta_roam": delta_roam,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "postprocessing": postprocessing,
            "eps": eps,
            "min_pts": min_pts,
            "return_anchors": return_anchors,
            "traj_cols": traj_cols,
            **kwargs,
        },
        n_jobs=n_jobs,
        print_progress=print_progress,
    )

    return pd.concat(results).reindex(data.index)


def soc_labels(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    look_back=True,
    reach_back=False,
    postprocessing=None,
    eps=None,
    min_pts=2,
    return_anchors=False,
    traj_cols=None,
    **kwargs
):
    """
    Scan a trajectory and assign each ping a stop label or -1 for noise.

    Sequence Oriented Clustering (SOC) considers each ping as the anchor
    point of a candidate stop. Stops that share a ping are merged.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float
        Maximum distance from the anchor point, in projected units or
        meters for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    look_back : bool, default True
        Include consecutive pings preceding the anchor point within
        ``delta_roam`` when computing the duration of the candidate stop.
    reach_back : bool, default False
        Assign the stop label to consecutive pings preceding the anchor
        point within ``delta_roam``, independently of ``look_back``.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    return_anchors : bool, default False
        Return the time of the most recent anchor point in the stop as
        ``anchor_time``. Pings preceding the first anchor use its time.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.Series or pd.DataFrame
        Cluster labels aligned with data.index. Noise pings have label -1.
        If return_anchors=True, include an anchor_time column.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")

    if postprocessing is not None:
        if postprocessing != 'dbscan':
            raise NotImplementedError(
                f"SOC postprocessing method '{postprocessing}' is not implemented"
            )
        if eps is None:
            raise ValueError("eps is required when postprocessing='dbscan'")
        if min_pts is None:
            raise ValueError("min_pts is required when postprocessing='dbscan'")

    t_key, coord_key1, coord_key2, use_datetime, use_lon_lat = utils._fallback_st_cols(data.columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    if traj_cols['user_id'] in data.columns and data[traj_cols['user_id']].nunique(dropna=False) > 1:
        raise ValueError("Multi-user data? Use soc_labels_per_user instead.")

    coords = data[[traj_cols[coord_key1], traj_cols[coord_key2]]].to_numpy(dtype='float64')
    if use_lon_lat:
        coords = coords[:, ::-1]  # haversine helpers expect [lat, lon]
    times = (to_timestamp(data[traj_cols[t_key]]) if use_datetime else data[traj_cols[t_key]]).to_numpy()

    n = len(data)
    labels = np.full(n, -1, dtype=int)
    cluster_id = -1
    if return_anchors:
        is_core = np.zeros(n, dtype=bool)

    # active[i] is the first ping of the candidate stop anchored at i.
    active = {}
    segment_start = 0
    for j in range(n):
        if j and times[j] - times[j - 1] > dt_max * 60:
            active.clear()
            segment_start = j

        # Find the first consecutive ping within delta_roam of j.
        # Distance is symmetric, so the same check extends or ends earlier stops.
        first = j
        if look_back or reach_back:
            while first > segment_start:
                if use_lon_lat:
                    dist = _haversine_distance(coords[first - 1], coords[j], radians=False)
                else:
                    dist = np.linalg.norm(coords[first - 1] - coords[j])
                if dist > delta_roam:
                    active.pop(first - 1, None)
                    break
                first -= 1
        active[j] = first

        # Only anchors before first still need a distance check.
        start = j + 1
        for i in list(active):
            if i < first:
                if use_lon_lat:
                    dist = _haversine_distance(coords[i], coords[j], radians=False)
                else:
                    dist = np.linalg.norm(coords[i] - coords[j])
                if dist > delta_roam:
                    del active[i]
                    continue

            start_time = times[active[i]] if look_back else times[i]
            if times[j] - start_time < dur_min * 60:
                continue

            # Merge candidate stops that share a labeled ping.
            start = min(start, active[i] if reach_back else i)
            if return_anchors:
                is_core[i] = True

        if start <= j:
            # Keep the earliest label when merging stops.
            cluster_id = next((c for c in labels[start:j] if c >= 0), cluster_id + 1)
            labels[start:j + 1] = cluster_id

    result = pd.Series(labels, index=data.index, name='cluster')
    if return_anchors:
        time_col = data[traj_cols[t_key]]
        if not use_datetime:
            time_col = time_col.astype('Int64')
        anchor_times = time_col.where(is_core).groupby(labels).ffill()
        anchor_times = anchor_times.groupby(labels).bfill()

    if postprocessing is not None:
        stop_table = utils.summarize_stops(
            data,
            result,
            complete_output=True,
            traj_cols=traj_cols,
        )

        stop_table[traj_cols['location_cluster']] = _detect_locations(
            stop_table,
            epsilon=eps,
            min_pts=min_pts,
            traj_cols=traj_cols,
        )
        relabeling = _merge_stops_from_agg(
            stop_table,
            traj_cols=traj_cols,
            t_key=t_key,
            use_datetime=use_datetime,
            time_thresh=dt_max,
            return_relabeling=True,
            merge_col=traj_cols['location_cluster'],
        )
        relabeling.loc[-1] = -1
        result = result.map(relabeling)

    if return_anchors:
        return pd.DataFrame({"cluster": result, "anchor_time": anchor_times})
    return result


def soc(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    look_back=True,
    reach_back=False,
    postprocessing=None,
    eps=None,
    min_pts=2,
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    **kwargs
):
    """
    Detect stops with Sequence Oriented Clustering (SOC).

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory with spatial and temporal columns.
    delta_roam : float
        Maximum distance from the anchor point, in projected units or
        meters for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    look_back : bool, default True
        Include consecutive pings preceding the anchor point within
        ``delta_roam`` when computing the duration of the candidate stop.
    reach_back : bool, default False
        Assign the stop label to consecutive pings preceding the anchor
        point within ``delta_roam``, independently of ``look_back``.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.DataFrame
        One row per detected stop.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    if (
        not data.empty
        and traj_cols_temp['user_id'] in data.columns
        and traj_cols_temp['user_id'] not in passthrough_cols
    ):
        passthrough_cols = passthrough_cols + [traj_cols_temp['user_id']]
    labels = soc_labels(
        data=data,
        delta_roam=delta_roam,
        dur_min=dur_min,
        dt_max=dt_max,
        look_back=look_back,
        reach_back=reach_back,
        postprocessing=postprocessing,
        eps=eps,
        min_pts=min_pts,
        traj_cols=traj_cols,
        **kwargs
    )
    return utils.summarize_stops(
        data,
        labels,
        complete_output=complete_output,
        passthrough_cols=passthrough_cols,
        keep_col_names=keep_col_names,
        traj_cols=traj_cols,
        **kwargs,
    )


def soc_per_user(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    look_back=True,
    reach_back=False,
    postprocessing=None,
    eps=None,
    min_pts=2,
    complete_output=False,
    passthrough_cols=None,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`soc` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float
        Maximum distance from the anchor point, in projected units or
        meters for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    look_back : bool, default True
        Include consecutive pings preceding the anchor point within
        ``delta_roam`` when computing the duration of the candidate stop.
    reach_back : bool, default False
        Assign the stop label to consecutive pings preceding the anchor
        point within ``delta_roam``, independently of ``look_back``.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop. The user identifier is retained automatically.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`soc`, including column mappings.

    Returns
    -------
    pd.DataFrame
        One row per detected stop.
    """
    traj_cols_temp = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    if traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("soc_per_user requires a 'user_id' column specified in traj_cols or kwargs.")

    grouped = data.groupby(traj_cols_temp['user_id'], sort=False)
    results = utils.applyParallel(
        grouped,
        soc,
        {
            "delta_roam": delta_roam,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "look_back": look_back,
            "reach_back": reach_back,
            "postprocessing": postprocessing,
            "eps": eps,
            "min_pts": min_pts,
            "complete_output": complete_output,
            "passthrough_cols": passthrough_cols,
            "traj_cols": traj_cols,
            **kwargs,
        },
        reset_index=True,
        n_jobs=n_jobs,
        print_progress=print_progress
    )

    return pd.concat(results, ignore_index=True)


def soc_labels_per_user(
    data,
    delta_roam,
    dur_min=5,
    dt_max=60,
    look_back=True,
    reach_back=False,
    postprocessing=None,
    eps=None,
    min_pts=2,
    return_anchors=False,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`soc_labels` separately for each user and concatenate labels.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    delta_roam : float
        Maximum distance from the anchor point, in projected units or
        meters for longitude/latitude.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    look_back : bool, default True
        Include consecutive pings preceding the anchor point within
        ``delta_roam`` when computing the duration of the candidate stop.
    reach_back : bool, default False
        Assign the stop label to consecutive pings preceding the anchor
        point within ``delta_roam``, independently of ``look_back``.
    postprocessing : {None, 'dbscan'}, optional
        Merge consecutive stops in the same DBSCAN location cluster
        separated by at most ``dt_max`` minutes.
    eps : float, optional
        DBSCAN neighborhood distance. Required when
        ``postprocessing='dbscan'``.
    min_pts : int, default 2
        Minimum number of stops in a DBSCAN neighborhood of radius
        ``eps``, including the stop itself.
    return_anchors : bool, default False
        Return the time of the most recent anchor point in the stop as
        ``anchor_time``. Pings preceding the first anchor use its time.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`soc_labels`, including column mappings.

    Returns
    -------
    pd.Series or pd.DataFrame
        Cluster labels aligned with data.index. Noise pings have label -1.
        If return_anchors=True, include an anchor_time column.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("soc_labels_per_user requires a 'user_id' column specified in traj_cols or kwargs.")

    grouped = data.groupby(traj_cols_temp['user_id'], sort=False)
    results = utils.applyParallel(
        grouped,
        soc_labels,
        {
            "delta_roam": delta_roam,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "look_back": look_back,
            "reach_back": reach_back,
            "postprocessing": postprocessing,
            "eps": eps,
            "min_pts": min_pts,
            "return_anchors": return_anchors,
            "traj_cols": traj_cols,
            **kwargs,
        },
        n_jobs=n_jobs,
        print_progress=print_progress,
    )

    return pd.concat(results).reindex(data.index)


def soc_vectorized_labels(
    data,
    delta_roam,
    dur_min=5,
    dt_max=np.inf,
    look_back=True,
    reach_back=False,
    return_anchors=False,
    traj_cols=None,
    **kwargs
):
    """
    Vectorized version of :func:`soc_labels`, retained for compatibility and
    potential speedups on long stops. By default, gaps are unlimited.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")

    t_key, coord_key1, coord_key2, use_datetime, use_lon_lat = utils._fallback_st_cols(data.columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )
    if traj_cols['user_id'] in data.columns and data[traj_cols['user_id']].nunique(dropna=False) > 1:
        raise ValueError(
            "Multi-user data? Use soc_labels_per_user instead."
        )

    if data.empty:
        return utils._get_empty_aux_df(
            data[traj_cols[t_key]], return_anchors=return_anchors
        )

    coords = data[[traj_cols[coord_key1], traj_cols[coord_key2]]].to_numpy(dtype='float64')
    if use_lon_lat:
        coords = coords[:, ::-1]  # haversine helpers expect [lat, lon]
    times = (to_timestamp(data[traj_cols[t_key]]) if use_datetime else data[traj_cols[t_key]]).to_numpy()

    n = len(data)
    idx = np.arange(n)

    # Eps-sequence [first, last] of every ping, grown one offset at a time
    # until its run hits a ping outside its circle. Forward runs always grow
    # fully since they link pings; backward runs stop at core status unless
    # reach_back links through them.
    first, last = idx.copy(), idx.copy()
    start = first if look_back else idx
    is_core = np.full(n, dur_min <= 0, dtype=bool)
    grow_back = (idx > 0) & (look_back | reach_back) & (reach_back | ~is_core)
    grow_fwd = idx < n - 1
    segment = np.cumsum(np.diff(times, prepend=times[0]) > dt_max * 60)
    offset = 1
    while grow_back.any() or grow_fwd.any():
        # Each pair serves the earlier anchor's forward search and the later
        # anchor's backward search. Slicing excludes wraparound at both ends.
        active_pairs = grow_fwd[:-offset] | grow_back[offset:]
        anchor_positions = idx[:-offset][active_pairs]
        neighbor_positions = idx[offset:][active_pairs]
        if use_lon_lat:
            dist = _haversine_distance(
                coords[anchor_positions].T, coords[neighbor_positions].T, radians=False
            )
        else:
            dist = np.linalg.norm(coords[anchor_positions] - coords[neighbor_positions], axis=1)
        within = dist <= delta_roam
        within &= segment[anchor_positions] == segment[neighbor_positions]

        extend_forward = grow_fwd[anchor_positions] & within
        extend_backward = grow_back[neighbor_positions] & within
        last[anchor_positions[extend_forward]] = neighbor_positions[extend_forward]
        first[neighbor_positions[extend_backward]] = anchor_positions[extend_backward]
        grow_fwd[anchor_positions] &= within & (neighbor_positions < n - 1)
        grow_back[neighbor_positions] &= within & (anchor_positions > 0)

        is_core = times[last] - times[start] >= dur_min * 60
        grow_back &= reach_back | ~is_core
        offset += 1

    # pings i and i + 1 are linked when a core ping at or before i reaches
    # forward past i, or with reach_back, a core ping after i reaches back to i
    linked = np.maximum.accumulate(np.where(is_core, last, -1))[:-1] > idx[:-1]
    if reach_back:
        linked |= np.minimum.accumulate(np.where(is_core, first, n)[::-1])[::-1][1:] <= idx[:-1]

    # a stop is a run of linked pings holding at least one core ping
    run_id = pd.Series(np.concatenate([[0], np.cumsum(~linked)]))
    in_stop = pd.Series(is_core).groupby(run_id).transform('any').to_numpy()
    labels = run_id.where(in_stop).rank(method='dense').sub(1).fillna(-1).astype(int).to_numpy()

    result = pd.Series(labels, index=data.index, name='cluster')
    if return_anchors:
        # pings before the first core ping of a stop take that core ping
        core_pos = pd.Series(np.where(is_core, idx, np.nan)).groupby(run_id)
        anchor_pos = core_pos.ffill().fillna(core_pos.transform('min'))
        anchor_times = pd.Series(
            data[traj_cols[t_key]].to_numpy()[anchor_pos.fillna(0).to_numpy(dtype=int)],
            index=data.index,
            dtype=data[traj_cols[t_key]].dtype if use_datetime else 'Int64',
        ).where(in_stop)
        return pd.DataFrame({"cluster": result, "anchor_time": anchor_times})
    return result


def grid_based_labels(data, time_thresh=np.inf, min_cluster_size=1, dur_min=0, traj_cols=None, **kwargs):
    """
    Detects stops in trajectory data based on time and each ping's location.

    Parameters
    ----------
    data : pd.DataFrame
        Input trajectory data containing temporal columns and a location column.
    time_thresh : float, default inf
        Maximum allowed gap in minutes between consecutive pings in a stop.
    min_cluster_size : int, default 1
        Minimum number of pings in a stop.
    dur_min : int, default 0
        Minimum duration in minutes for a valid stop.
    traj_cols : dict, optional
        Mapping for 'timestamp', 'datetime', or 'location_id'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.Series
        Integer cluster labels aligned with `data.index`. Noise gets labels of –1.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")
    if data.empty:
        return utils._get_empty_aux_df()
    # Decide on temporal column to use
    t_key, use_datetime = loader._fallback_time_cols_dt(data.columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(
        data.columns, traj_cols, kwargs, warn=False
    )

    if traj_cols['location_id'] not in data.columns:
            raise ValueError(f"Missing {traj_cols['location_id']} column in {data.columns}."
                            "pass `location_id` as keyword argument or in traj_cols."
                            )

    if traj_cols['user_id'] in data.columns:
        arr = data[traj_cols['user_id']].values
        first = arr[0]
        if any(x != first for x in arr[1:]):
            raise ValueError("grid_based cannot be run on multi-user data. Use grid_based_per_user instead.")

    ts = (to_timestamp(data[traj_cols[t_key]]) if use_datetime else data[traj_cols[t_key]]).to_numpy()
    loc = data[traj_cols['location_id']].to_numpy()
    missing = pd.isna(loc)
        
    labels = np.full(len(data), -1)
    
    i= 0 # index to traverse data
    c = 0 # cluster label counter
    n = len(data)

    while i < n:
        t_i, loc_i = ts[i], loc[i]
        
        if missing[i]:
            i += 1
            continue
        
        # find first index where location changes or gap exceeds threshold
        j = i + 1
        while j < n:
            if (
                missing[j]
                or loc[j] != loc_i
                or ts[j] - ts[j - 1] > time_thresh * 60
            ):
                break
            j += 1

        if j - i >= min_cluster_size:
            if (ts[j-1] - t_i) >= dur_min*60:
                labels[i:j] = c
                c += 1
        i = j
    
    return pd.Series(labels, index=data.index, name='cluster')

def grid_based(
    data,
    time_thresh=120,
    min_cluster_size=2,
    dur_min=5,
    complete_output=False,
    passthrough_cols=None,
    traj_cols=None,
    **kwargs
):
    """
    Detect stops in trajectory data using a grid/location-based segmentation, then summarize them.

    Parameters
    ----------
    data : pd.DataFrame
        Input trajectory data with temporal and location columns.
    time_thresh : float, default 120
        Maximum allowed gap in minutes between consecutive pings in a stop.
    min_cluster_size : int, default 2
        Minimum number of pings in a stop.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop.
    traj_cols : dict, optional
        Mapping for 'timestamp', 'datetime', or 'location_id'.
    **kwargs
        Passed along to column detection helper.

    Returns
    -------
    pd.DataFrame
        One row per stop, summarizing its centroid/medoid, duration, and optionally full stats.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    labels = grid_based_labels(
        data,
        time_thresh=time_thresh,
        min_cluster_size=min_cluster_size,
        dur_min=dur_min,
        traj_cols=traj_cols,
        **kwargs
    )
       
    merged = data.join(labels)
    merged = merged[merged.cluster != -1]

    empty_stops = utils._get_empty_stop_df(
        data,
        complete_output,
        passthrough_cols,
        traj_cols,
        keep_col_names=True,
        is_grid_based=True,
        **kwargs,
    )

    if merged.empty:
        return empty_stops

    stop_table = merged.groupby('cluster', as_index=False, sort=False).apply(
        lambda grp: utils.summarize_stop_grid(
            grp,
            complete_output=complete_output,
            traj_cols=traj_cols,
            keep_col_names=True,
            passthrough_cols=passthrough_cols,
            **kwargs
        ),
        include_groups=False
    ).reset_index(drop=True)

    if complete_output:
        pass #implement diameter, centroid for location_id being an h3_cell
        
    return utils._cast_to_stop_schema(stop_table, empty_stops)

def grid_based_per_user(
    data,
    time_thresh=120,
    min_cluster_size=2,
    dur_min=5,
    complete_output=False,
    passthrough_cols=None,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`grid_based` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame
        Input ping table containing time, location, and user identifier columns.
    time_thresh : float, default 120
        Maximum allowed gap in minutes between consecutive pings in a stop.
    min_cluster_size : int, default 2
        Minimum number of pings in a stop.
    dur_min : int, default 5
        Minimum duration in minutes for a valid stop.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop. The user identifier is retained
        automatically.
    traj_cols : dict, optional
        Mapping for 'timestamp', 'datetime', or 'location_id'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`grid_based`, including column mappings.

    Returns
    -------
    pd.DataFrame
        Concatenated stop table with stops from all users. The user identifier
        is retained, and the row index is reset.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    # Parse user_id
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if traj_cols_temp['user_id'] not in data.columns:
        raise ValueError(f"No 'user_id' column found in Index {data.columns} or specified in traj_cols or kwargs.")

    uid = traj_cols_temp['user_id']
    pt_cols = passthrough_cols.copy()
    for col in [uid, traj_cols_temp['date']]:
        if col not in pt_cols:
            pt_cols.append(col)
    
    grouped = data.groupby(uid, sort=False, as_index=False)
    results = utils.applyParallel(
        grouped,
        grid_based,
        {
            "time_thresh": time_thresh,
            "min_cluster_size": min_cluster_size,
            "dur_min": dur_min,
            "complete_output": complete_output,
            "passthrough_cols": pt_cols,
            "traj_cols": traj_cols,
            **kwargs,
        },
        reset_index=True,
        n_jobs=n_jobs,
        print_progress=print_progress,
    )
        
    return pd.concat(results, ignore_index=True)


def grid_based_labels_per_user(
    data,
    time_thresh=np.inf,
    min_cluster_size=1,
    dur_min=0,
    traj_cols=None,
    n_jobs=1,
    print_progress=False,
    **kwargs
):
    """
    Run :func:`grid_based_labels` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame
        Input ping table containing time, location, and user identifier columns.
    time_thresh : float, default inf
        Maximum allowed gap in minutes between consecutive pings in a stop.
    min_cluster_size : int, default 1
        Minimum number of pings in a stop.
    dur_min : int, default 0
        Minimum duration in minutes for a valid stop.
    traj_cols : dict, optional
        Mapping for 'timestamp', 'datetime', or 'location_id'.
        Use 'user_id' to map a differently named user column.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    **kwargs
        Additional arguments passed to :func:`grid_based_labels`, including column mappings.

    Returns
    -------
    pd.Series
        Cluster labels aligned with data.index. Labels are local to each user;
        noise pings have label -1.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("grid_based_labels_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']

    grouped = data.groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        grid_based_labels,
        {
            "time_thresh": time_thresh,
            "min_cluster_size": min_cluster_size,
            "dur_min": dur_min,
            "traj_cols": traj_cols,
            **kwargs,
        },
        n_jobs=n_jobs,
        print_progress=print_progress,
    )

    return pd.concat(results).reindex(data.index)


__all__ = [
    "detect_stops_labels",
    "detect_stops",
    "detect_stops_per_user",
    "detect_stops_labels_per_user",
    "lachesis_labels",
    "lachesis",
    "lachesis_per_user",
    "lachesis_labels_per_user",
    "grid_based_labels",
    "grid_based",
    "grid_based_per_user",
    "grid_based_labels_per_user",
]
