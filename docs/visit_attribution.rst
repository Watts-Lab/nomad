=================
Visit Attribution
=================

Recurring locations
===================

``detect_locations`` clusters a single user's coordinate rows with DBSCAN,
Infomap (``method='infomap'``), or a custom callable. It returns a Series aligned
to the input rows. Infomap labels default to ``location_cluster``. DBSCAN and
custom labels default to ``location_id`` and still accept that column mapping.
Use ``traj_cols={'location_cluster': 'place'}`` to name the result for any method.

.. code-block:: python

   from nomad.visit_attribution.visit_attribution import detect_locations

   stops['location_cluster'] = detect_locations(stops, epsilon=50)

``epsilon`` sets the maximum distance between neighboring pings, or between
neighboring stop coordinates when clustering a stop table.
Distances use projected coordinate units, or meters for longitude/latitude.
Noise rows receive individual location clusters. ``return_locations=True`` also
returns centers, convex-hull extents, and row counts for projected coordinates.

With ``method='infomap'``, rows within ``epsilon`` of each other are linked,
weighted by the larger number of rows sharing either coordinate, and Infomap
splits that network into locations. Rows with no neighbor get their own location.

For trajectory stop detection using Infomap, see :ref:`infostop`.
To attribute Infostop visits to buildings, use ``location_cluster`` as ``cluster_label``
in ``point_in_polygon(method='majority')``; see :ref:`infostop`.
