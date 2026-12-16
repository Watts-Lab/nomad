import numpy as np
import pandas as pd

import nomad.io.base as loader


def fill_timestamp_gaps(first_time, last_time, stop_table):
    """Add unassigned intervals between timestamp-based stops."""
    if stop_table.empty:
        return stop_table.copy()

    stops = stop_table.sort_values('start_timestamp').reset_index(drop=True)
    starts = stops['start_timestamp'].to_numpy()
    ends = starts + stops['duration'].to_numpy() * 60
    gap_starts = np.concatenate(([first_time], ends))
    gap_ends = np.concatenate((starts, [last_time]))
    has_gap = gap_starts < gap_ends

    gaps = pd.DataFrame(
        {
            'start_timestamp': gap_starts[has_gap],
            'duration': (gap_ends[has_gap] - gap_starts[has_gap]) // 60,
            'building_id': 'None',
        }
    ).reindex(columns=stops.columns)

    return (
        pd.concat([stops, gaps], ignore_index=True)
        .sort_values('start_timestamp')
        .reset_index(drop=True)
    )


def _merge_stops_from_agg(
    stops,
    traj_cols,
    t_key,
    use_datetime,
    time_thresh=60,
    return_relabeling=False,
    merge_col=None,
):
    """
    Merge a chronological single-user stop table or return its relabeling.

    Stops with a merge label of -1, "-1", or a missing value each form a
    separate visit. Relabeling maps each input stop's cluster to its visit.
    """
    start_col = traj_cols[t_key]
    end_t_key = traj_cols['end_datetime' if use_datetime else 'end_timestamp']
    end_col_present = end_t_key in stops.columns
    duration_col_present = traj_cols['duration'] in stops.columns
    stop_rows = stops.reset_index(drop=True)

    if not end_col_present:
        if not duration_col_present:
            raise ValueError("Stops must contain either a matching end time or duration column")
        if use_datetime:
            stop_rows[end_t_key] = stop_rows[start_col] + pd.to_timedelta(
                stop_rows[traj_cols['duration']], unit='min'
            )
        else:
            stop_rows[end_t_key] = (
                stop_rows[start_col] + stop_rows[traj_cols['duration']] * 60
            )

    gap_threshold = (
        pd.to_timedelta(time_thresh, unit='min')
        if use_datetime else time_thresh * 60
    )
    if merge_col is None:
        merge_col = traj_cols['location_id']
    locations = stop_rows[merge_col]
    location_codes = pd.Series(pd.factorize(locations, sort=False)[0])
    known_location = locations.notna() & ~locations.isin([-1, '-1'])
    same_location = known_location & location_codes.eq(location_codes.shift())
    sequence_id = (~same_location).cumsum()
    # A running maximum handles intervals contained inside a longer stop.
    previous_end = stop_rows.groupby(sequence_id, sort=False)[end_t_key].cummax().shift()
    new_visit = (
        ~same_location | stop_rows[start_col].sub(previous_end).gt(gap_threshold)
    ).fillna(True)
    visit_id = new_visit.cumsum() - 1
    if return_relabeling:
        return pd.Series(visit_id.to_numpy(), index=stop_rows['cluster'], name='cluster')

    columns = [start_col, end_t_key, merge_col]
    if traj_cols['user_id'] in stop_rows.columns:
        columns.append(traj_cols['user_id'])
    merged = stop_rows.loc[new_visit, columns].copy()
    merged[end_t_key] = stop_rows.groupby(visit_id, sort=False)[end_t_key].max().array
    if duration_col_present:
        duration = merged[end_t_key] - merged[start_col]
        if use_datetime:
            duration = duration.dt.total_seconds()
        merged[traj_cols['duration']] = (duration / 60).astype(int)

    merged.index = stops.index[new_visit.to_numpy()]
    merged.index.name = stops.index.name
    if not end_col_present:
        merged = merged.drop(columns=end_t_key)
    merged.insert(0, 'cluster', visit_id[new_visit].to_numpy())
    return merged


def merge_stops(
    data,
    time_thresh=60,
    location_col=None,
    method='grid_based',
    algorithm=None,
    algorithm_kwargs=None,
    traj_cols=None,
    merge_stop_method='break',
    is_stop_table=None,
    **kwargs
):
    """
    Merge consecutive stops at the same location.

    Parameters
    ----------
    data : pd.DataFrame
        Ping table or stop table containing time and location columns. A stop
        table also contains an end time or duration. Rows must be ordered by time.
    time_thresh : float, default 60
        Largest gap in minutes between consecutive pings or between one stop's
        end and the next stop's start in the same visit. For custom ping-table
        methods, a value in ``algorithm_kwargs`` takes precedence.
    location_col : str, optional
        Location identifier column. Defaults to the ``location_id`` mapping in
        ``traj_cols``.
    merge_stop_method : {'break', 'ignore'}, default 'break'
        For ping tables, how missing location labels between pings at the same
        location is handled. ``'break'`` keeps the stops separate; ``'ignore'``
        merges them across the noise when the gap is within ``time_thresh``.
        Pings with location label -1, "-1", or a missing value get the cluster
        label -1 in the output. In stop tables, each row with merge
        label -1, "-1", or a missing value keeps its own visit and merge label.
    method : {'grid_based', 'custom'}, default 'grid_based'
        Stop-detection method used for a location-labeled ping table. This is
        ignored when ``data`` is a stop table.
    algorithm : callable, optional
        Stop-detection callable required when ``method='custom'``.
        It must return integer cluster labels aligned with the supplied pings,
        as a Series or a DataFrame with a ``cluster`` column.
    algorithm_kwargs : dict, optional
        Arguments for a custom stop-detection callable.
    traj_cols : dict, optional
        Trajectory-column mappings.
    is_stop_table : bool, optional
        Specify the input type explicitly. By default, an end time or duration
        column identifies a stop table.
    **kwargs
        Additional trajectory-column mappings.

    Returns
    -------
    pd.DataFrame
        One row per visit for stop input. For ping input, the original rows
        with updated ``cluster`` labels. Empty input is returned as supplied.
    """
    if data.empty:
        return data

    columns = data.columns
    t_key, use_datetime = loader._fallback_time_cols_dt(columns, traj_cols, kwargs)
    traj_cols = loader._parse_traj_cols(columns, traj_cols, kwargs, warn=False)
    if location_col is None:
        location_col = traj_cols['location_id']
    user_col = traj_cols['user_id']
    if user_col in columns and data[user_col].nunique(dropna=False) > 1:
        raise ValueError(
            "merge_stops expects one user per call; group the input by user_id "
            "and call merge_stops for each group."
        )
    time_col = traj_cols[t_key]
    if not data[time_col].is_monotonic_increasing:
        raise ValueError(f"'{time_col}' must be monotonically increasing")

    if is_stop_table is None:
        is_stop_table = (
            loader._has_end_cols(columns, traj_cols)
            or loader._has_duration_cols(columns, traj_cols)
        )
    if is_stop_table:
        return _merge_stops_from_agg(
            data,
            traj_cols=traj_cols,
            t_key=t_key,
            use_datetime=use_datetime,
            time_thresh=time_thresh,
            merge_col=location_col,
        )

    if merge_stop_method not in ('break', 'ignore'):
        raise ValueError("merge_stop_method must be 'break' or 'ignore'")
    if method == 'grid_based':
        if algorithm is not None or algorithm_kwargs is not None:
            raise ValueError("algorithm and algorithm_kwargs require method='custom'")
        # Lachesis imports _merge_stops_from_agg from this module.
        from nomad.stop_detection.sequential_algs import grid_based_labels

        algorithm = grid_based_labels
    elif method != 'custom':
        raise NotImplementedError(f"merge_stops method '{method}' is not implemented")

    # Pass only the selected time mapping so the detector uses the validated column.
    for key in ('timestamp', 'datetime', 'start_timestamp', 'start_datetime'):
        if key != t_key:
            del traj_cols[key]
    traj_cols['location_id'] = location_col
    algorithm_kwargs = {
        'time_thresh': time_thresh,
        **(algorithm_kwargs or {}),
        'traj_cols': traj_cols,
    }
    locations = data[location_col]
    attributed = (locations.notna() & ~locations.isin([-1, '-1'])).to_numpy()
    has_unassigned = not attributed.all()
    split_runs = method == 'custom' and merge_stop_method == 'break' and has_unassigned
    pings = data
    if merge_stop_method == 'ignore':
        batches = [attributed]
    elif split_runs:
        boundaries = np.flatnonzero(np.diff(attributed, prepend=False, append=False))
        batches = (slice(start, end) for start, end in boundaries.reshape(-1, 2))
    else:
        batches = [slice(None)]
        if has_unassigned:
            # Grid labels break at missing locations. Preserve exact integer IDs.
            location_values = locations.to_numpy(dtype=object, copy=True)
            location_values[~attributed] = None
            pings = data.assign(**{location_col: location_values})

    labels = np.full(len(data), -1)
    next_label = 0
    for rows in batches:
        batch = pings.iloc[rows]
        if batch.empty:
            continue
        ping_labels = algorithm(data=batch, **algorithm_kwargs)
        if isinstance(ping_labels, pd.DataFrame):
            ping_labels = ping_labels['cluster']
        if split_runs:
            codes, clusters = pd.factorize(ping_labels.where(ping_labels.ge(0)))
            labels[rows] = np.where(codes >= 0, codes + next_label, -1)
            next_label += len(clusters)
        else:
            labels[rows] = ping_labels.to_numpy()
    return data.assign(cluster=labels)
