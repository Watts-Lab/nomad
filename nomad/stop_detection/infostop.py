"""Infostop: sequential stop detection and clustering of stops with Infomap."""

import geopandas as gpd
import numpy as np
import pandas as pd

import nomad.io.base as loader
from nomad.stop_detection import utils
from nomad.stop_detection.postprocessing import _merge_stops_from_agg
from nomad.stop_detection.sequential_algs import detect_stops_labels
from nomad.visit_attribution.visit_attribution import _detect_locations


def infostop_labels(
    data,
    r1,
    r2,
    dur_min=5,
    dt_max=60,
    traj_cols=None,
    return_location_clusters=False,
    seed=123,
    num_trials=50,
    merge_stop_method='break',
    method='medoid',
    **kwargs
):
    """
    Detect stops and cluster them with Infomap. Assign each ping a visit label
    or -1 for noise.

    Parameters
    ----------
    data : pd.DataFrame or GeoDataFrame
        Input trajectory with spatial and temporal columns.
    r1 : float
        Maximum distance from a ping to the anchor point of the candidate stop.
    r2 : float
        Maximum distance between stop centroids for an Infomap graph edge.
    dur_min : int, default 5
        Minimum duration in minutes for a stationary event.
    dt_max : int, default 60
        Maximum allowed gap in minutes between consecutive pings in a visit.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', 'datetime',
        or 'location_cluster'.
    return_location_clusters : bool, default False
        Also return the cluster of stops to which each ping belongs.
    seed : int, default 123
        Infomap random seed.
    num_trials : int, default 50
        Number of Infomap trials; the best partition is kept.
    merge_stop_method : {'break', 'ignore'}, default 'break'
        Whether noise pings between two events at the same location split them
        into separate visits (``'break'``) or are ignored so the events form
        one visit (``'ignore'``). Ignored noise pings keep the label -1.
    method : {'first', 'centroid', 'medoid'}, default 'medoid'
        Anchor point that defines the circular containment area in the first
        stage of stop detection. Use the first ping, the running coordinate-wise
        mean, or the running medoid, respectively.
    **kwargs
        Passed along to the column-detection helper.

    Returns
    -------
    pd.Series or pd.DataFrame
        Visit labels aligned with ``data.index``. When both columns are returned,
        ``cluster`` identifies a cluster of pings and ``location_cluster``
        identifies a cluster of stops.

    Notes
    -----
    Stops in the first stage come from ``detect_stops_labels``.
    Their centroids use a circular mean for longitude and are clustered by
    ``detect_locations(method='infomap')``,
    and ``_merge_stops_from_agg`` merges consecutive events into visits unless
    the location changes, the gap exceeds ``dt_max``, or noise intervenes and
    ``merge_stop_method='break'``. Distances are in
    projected units, or meters for longitude/latitude.
    """
    if not isinstance(data, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError("Input 'data' must be a pandas DataFrame or GeoDataFrame.")

    if method not in ('first', 'centroid', 'medoid'):
        raise ValueError("method must be 'first', 'centroid', or 'medoid'")
    if merge_stop_method not in ('break', 'ignore'):
        raise ValueError("merge_stop_method must be 'break' or 'ignore'")
    t_key, _, _, use_datetime, _ = utils._fallback_st_cols(data.columns, traj_cols, kwargs)
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    user_col = traj_cols_temp['user_id']
    if user_col in data.columns and data[user_col].nunique(dropna=False) > 1:
        raise ValueError("Multi-user data? Use infostop_labels_per_user instead.")
    location_col = traj_cols_temp['location_cluster']

    events = detect_stops_labels(
        data, delta_roam=r1, dt_max=dt_max, dur_min=dur_min,
        method='sliding' if method == 'first' else method, traj_cols=traj_cols, **kwargs,
    )
    visits = pd.Series(-1, index=data.index, name='cluster')
    locations = pd.Series(pd.NA, index=data.index, dtype='Int64')
    if (events >= 0).any():
        stops = utils.summarize_stops(data, events, coord_agg='centroid', traj_cols=traj_cols, **kwargs)
        stop_locations = _detect_locations(
            stops, epsilon=r2, method='infomap',
            algorithm_kwargs={'seed': seed, 'num_trials': num_trials},
            traj_cols=traj_cols, **kwargs,
        )
        locations = events.map(stop_locations.set_axis(stops['cluster'])).astype('Int64')

        # One row per run of equal event labels, noise runs included.
        labels = events.to_numpy()
        transitions = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        first = np.concatenate(([0], transitions))
        last = np.concatenate((transitions - 1, [len(labels) - 1]))
        times = data[traj_cols_temp[t_key]]
        end_t_key = 'end_datetime' if use_datetime else 'end_timestamp'
        segments = pd.DataFrame({
            'cluster': labels[first],
            traj_cols_temp[t_key]: times.iloc[first].to_numpy(),
            traj_cols_temp[end_t_key]: times.iloc[last].to_numpy(),
            location_col: locations.iloc[first].to_numpy(),
        })
        if merge_stop_method == 'ignore':
            segments = segments.loc[segments['cluster'] != -1]
        # Give each segment a unique ID, including segments of noise pings.
        segment_relabeling = _merge_stops_from_agg(
            segments.assign(cluster=segments.index),
            traj_cols=traj_cols_temp,
            t_key=t_key,
            use_datetime=use_datetime,
            time_thresh=dt_max,
            return_relabeling=True,
            merge_col=location_col,
        )
        is_event = segments['cluster'].ne(-1)
        relabeling = pd.Series(
            pd.factorize(segment_relabeling[is_event])[0],
            index=segments.loc[is_event, 'cluster'],
        )
        relabeling.loc[-1] = -1
        visits = events.map(relabeling).rename('cluster')

    if return_location_clusters:
        return pd.DataFrame({'cluster': visits, location_col: locations.fillna(-1).astype(int)}, index=data.index)
    return visits


def infostop(
    data,
    r1,
    r2,
    dur_min=5,
    dt_max=60,
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    seed=123,
    num_trials=50,
    merge_stop_method='break',
    method='medoid',
    coord_agg='centroid',
    **kwargs
):
    """
    Infostop stop detection with summarization.

    Parameters
    ----------
    data : pd.DataFrame or GeoDataFrame
        Input trajectory with spatial and temporal columns.
    r1, r2, dur_min, dt_max, seed, num_trials, merge_stop_method
        See :func:`infostop_labels`.
    method : {'first', 'centroid', 'medoid'}, default 'medoid'
        Anchor used to detect stops. See :func:`infostop_labels`.
    coord_agg : {'centroid', 'medoid'}, default 'centroid'
        Coordinates reported for each visit in the stop table.
    complete_output : bool, default False
        If True, include additional summary statistics in output.
    passthrough_cols : list, optional
        Columns to retain (and summarize/propagate) per stop.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for column names.
    **kwargs
        Passed along to the column-detection helper.

    Returns
    -------
    pd.DataFrame
        One row per visit, including its ``location_cluster``. The reported
        coordinates are determined by coord_agg.

    Raises
    ------
    ValueError if multiple users found; use infostop_per_user instead.
    """
    passthrough_cols = [] if passthrough_cols is None else passthrough_cols
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    location_col = traj_cols_temp['location_cluster']
    labels = infostop_labels(
        data=data,
        r1=r1,
        r2=r2,
        dur_min=dur_min,
        dt_max=dt_max,
        return_location_clusters=True,
        seed=seed,
        num_trials=num_trials,
        merge_stop_method=merge_stop_method,
        method=method,
        traj_cols=traj_cols,
        **kwargs
    )
    data = data.assign(**{location_col: labels[location_col].astype('Int64')})
    for col in (location_col, traj_cols_temp['user_id']):
        if col in data.columns and col not in passthrough_cols:
            passthrough_cols = passthrough_cols + [col]
    return utils.summarize_stops(
        data,
        labels['cluster'],
        coord_agg=coord_agg,
        complete_output=complete_output,
        passthrough_cols=passthrough_cols,
        keep_col_names=keep_col_names,
        traj_cols=traj_cols,
        **kwargs,
    )


def infostop_per_user(
    data,
    r1,
    r2,
    dur_min=5,
    dt_max=60,
    complete_output=False,
    passthrough_cols=None,
    keep_col_names=True,
    traj_cols=None,
    merge_stop_method='break',
    n_jobs=1,
    print_progress=False,
    method='medoid',
    coord_agg='centroid',
    **kwargs
):
    """
    Run :func:`infostop` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    r1 : float
        Maximum distance from a ping to the anchor point of a candidate stop,
        in projected units or meters for longitude/latitude.
    r2 : float
        Maximum distance between stop centroids for an Infomap graph edge,
        in projected units or meters for longitude/latitude.
    dur_min : float, default 5
        Minimum duration in minutes for a stop.
    dt_max : float, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    coord_agg : {'centroid', 'medoid'}, default 'centroid'
        Coordinates reported for each visit in the stop table.
    complete_output : bool, default False
        Whether to include additional stop statistics in output.
    passthrough_cols : list of str, optional
        Columns to retain per stop. The user identifier is retained
        automatically.
    keep_col_names : bool, default True
        Whether to keep original column names in output.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'location_cluster' to name the cluster of stops.
        Use 'user_id' to map a differently named user column.
    merge_stop_method : {'break', 'ignore'}, default 'break'
        Whether noise pings split visits or are ignored when merging events
        at the same location. Ignored noise pings keep the label -1.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    method : {'first', 'centroid', 'medoid'}, default 'medoid'
        Anchor point used by the stop-detection algorithm.
        See :func:`infostop` for each option.
    **kwargs
        Additional arguments passed to :func:`infostop`, including column mappings.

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
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("infostop_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']

    pt_cols = passthrough_cols if uid in passthrough_cols else passthrough_cols + [uid]

    grouped = data.groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        infostop,
        {
            "r1": r1,
            "r2": r2,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "coord_agg": coord_agg,
            "complete_output": complete_output,
            "passthrough_cols": pt_cols,
            "keep_col_names": keep_col_names,
            "traj_cols": traj_cols,
            "method": method,
            "merge_stop_method": merge_stop_method,
            **kwargs,
        },
        reset_index=True,
        n_jobs=n_jobs,
        print_progress=print_progress
    )
    return pd.concat(results, ignore_index=True)


def infostop_labels_per_user(
    data,
    r1,
    r2,
    dur_min=5,
    dt_max=60,
    traj_cols=None,
    return_location_clusters=False,
    merge_stop_method='break',
    n_jobs=1,
    print_progress=False,
    method='medoid',
    **kwargs
):
    """
    Run :func:`infostop_labels` separately for each user and concatenate results.

    Parameters
    ----------
    data : pd.DataFrame or gpd.GeoDataFrame
        Input trajectory containing a user identifier and the columns required
        by the stop-detection algorithm.
    r1 : float
        Maximum distance from a ping to the anchor point of a candidate stop,
        in projected units or meters for longitude/latitude.
    r2 : float
        Maximum distance between stop centroids for an Infomap graph edge,
        in projected units or meters for longitude/latitude.
    dur_min : float, default 5
        Minimum duration in minutes for a stop.
    dt_max : float, default 60
        Maximum allowed gap in minutes between consecutive pings in a stop.
    traj_cols : dict, optional
        Mapping for 'x', 'y', 'longitude', 'latitude', 'timestamp', or 'datetime'.
        Use 'location_cluster' to name the cluster of stops.
        Use 'user_id' to map a differently named user column.
    return_location_clusters : bool, default False
        Whether to return location_cluster alongside visit labels.
    merge_stop_method : {'break', 'ignore'}, default 'break'
        Whether noise pings split visits or are ignored when merging events
        at the same location. Ignored noise pings keep the label -1.
    n_jobs : int, default 1
        Number of parallel jobs. 1 executes sequentially.
    print_progress : bool, default False
        Whether to show a progress bar.
    method : {'first', 'centroid', 'medoid'}, default 'medoid'
        Anchor point used by the stop-detection algorithm.
        See :func:`infostop_labels` for each option.
    **kwargs
        Additional arguments passed to :func:`infostop_labels`, including column mappings.

    Returns
    -------
    pd.Series or pd.DataFrame
        Visit labels aligned with ``data.index``. Labels are local to each user;
        noise pings have label -1.
        If return_location_clusters=True, include a location_cluster column.

    Raises
    ------
    ValueError
        If the user identifier column is missing after applying column mappings.
    """
    traj_cols_temp = loader._parse_traj_cols(data.columns, traj_cols, kwargs, warn=False)
    if 'user_id' not in traj_cols_temp or traj_cols_temp['user_id'] not in data.columns:
        raise ValueError("infostop_labels_per_user requires a 'user_id' column specified in traj_cols or kwargs.")
    uid = traj_cols_temp['user_id']

    grouped = data.reset_index(drop=True).groupby(uid, sort=False)
    results = utils.applyParallel(
        grouped,
        infostop_labels,
        {
            "r1": r1,
            "r2": r2,
            "dur_min": dur_min,
            "dt_max": dt_max,
            "return_location_clusters": return_location_clusters,
            "traj_cols": traj_cols,
            "method": method,
            "merge_stop_method": merge_stop_method,
            **kwargs,
        },
        n_jobs=n_jobs,
        print_progress=print_progress,
    )
    return pd.concat(results).reindex(pd.RangeIndex(len(data))).set_axis(data.index)


__all__ = [
    "infostop_labels",
    "infostop",
    "infostop_per_user",
    "infostop_labels_per_user",
]
