.. _stop_detection:

==============
Stop Detection
==============

Stop detection is the process of identifying stationary periods in GPS mobility 
trajectories. It distinguishes between **stops** (meaningful stationary locations) 
and **trips** (movement between stops), which is fundamental for understanding 
human mobility patterns.

Overview of stop-detection methods
===================================

A comparison of the stop-detection algorithms in NOMAD is shown below.
For density-based methods, ``dur_min`` specifies the minimum stop duration in minutes.

.. figure:: _static/stop_detection/benchmarking_runtime.png
   :target: source/benchmarking_of_stop_detection_algorithms.html
   :align: center
   :width: 80%

   Runtime comparison of stop-detection algorithms.


.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Method name
     - Parameters
     - Description

   * - :ref:`ta_dbscan <dbscan_stop>`
     - dist_thresh, min_pts, time_thresh, dur_min
     - Density-based clustering that finds stops as spatial clusters where points are within distance and time thresholds

   * - :ref:`st_hdbscan <hdbscan_stop>`
     - time_thresh, min_pts, min_cluster_size, dur_min
     - Hierarchical density-based clustering that adapts to varying density levels and automatically selects clusters

   * - :ref:`grid_based <grid_based_stop>`
     - time_thresh, min_cluster_size, dur_min
     - Tessellation-based approach that groups consecutive pings in the same spatial cell for privacy-aware stop detection

   * - :ref:`lachesis <lachesis_stop>`
     - dt_max, delta_roam, dur_min
     - Sequential algorithm that scans trajectories chronologically, identifying stops based on spatial diameter and temporal gaps


.. _dbscan_stop:

DBSCAN
======

The TA-DBSCAN (Temporal-Augmented DBSCAN) algorithm is an adaptation of DBSCAN. Unlike in plain DBSCAN, we also incorporate the time dimension to determine if two pings are "neighbors". This implementation relies on 3 parameters:

* ``time_thresh`` defines the maximum time difference (in minutes) between two consecutive pings for them to be considered neighbors within the same cluster.
* ``dist_thresh`` specifies the maximum spatial distance (in meters) between two pings for them to be considered neighbors.
* ``min_pts`` sets the minimum number of neighbors required for a ping to form a cluster.

Notice that this method also works with **geographic coordinates** (lon, lat), using Haversine distance.

**Source:** Ester, M., Kriegel, H. P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)*, 226-231.

.. figure:: _static/stop_detection/tadbscan_demo.png
   :target: source/tadbscan_demo.html
   :align: center
   :width: 80%

   TA-DBSCAN stops with post-processing. See the :doc:`full example <source/tadbscan_demo>`.


.. _hdbscan_stop:

HDBSCAN
=======

The HDBSCAN algorithm constructs a hierarchy of non-overlapping clusters from different radius values and selects those that maximize stability.

**Source:** Campello, R. J., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *Pacific-Asia Conference on Knowledge Discovery and Data Mining (PAKDD)*, 160-172.

.. figure:: _static/stop_detection/hdbscan_demo.png
   :target: source/hdbscan_demo.html
   :align: center
   :width: 80%

   HDBSCAN stops with post-processing. See the :doc:`full example <source/hdbscan_demo>`.


.. _grid_based_stop:

Grid-based
==========

The stop detection algorithms implemented in ``nomad`` support different combinations of input formats that are common in commercial datasets, detecting default names when possible:

- timestamps in ``datetime64[ns, tz]`` or as unix seconds in integers
- geographic coordinates (``lon``, ``lat``) which use the Haversine distance or projected coordinates (``x``, ``y``) using meters and euclidean distance.
- Alternatively, if locations are only given through a spatial index like H3 or geohash, there is a **grid_based** clustering algorithm requiring no coordinates.

The algorithms work with the same call, provided there is at least a pair of coordinates (or a location/spatial index) as well as at least a temporal column.

**Source:** NOMAD implementation using spatial tessellation (H3, S2) for trajectory segmentation.

.. figure:: _static/stop_detection/grid_based_demo.png
   :target: source/grid_based_demo.html
   :align: center
   :width: 80%

   Grid-based stops. See the :doc:`full example <source/grid_based_demo>`.


.. _lachesis_stop:

Lachesis
========

The Lachesis algorithm is a sequential algorithm inspired by the one in *Project Lachesis: Parsing and Modeling Location Histories* (Hariharan & Toyama). This algorithm for extracting stays is dependent on two parameters: the roaming distance and the stay duration.

* Roaming distance represents the maximum distance an object can move away from a point location and still be considered to be staying at that location.
* Stop duration is the minimum amount of time an object must spend within the roaming distance of a location to qualify as a stop.

The algorithm identifies stops as contiguous sequences of pings that stay within the roaming distance for at least the duration of the stop duration.

This algorithm has the following parameters, which determine the size of the resulting stops:

* ``dur_min``: Minimum duration for a stay in minutes.
* ``dt_max``: Maximum time gap permitted between consecutive pings in a stay in minutes (dt_max should be greater than dur_min).
* ``delta_roam``: Maximum roaming distance for a stay in meters.

**Source:** Hariharan, R., & Toyama, K. (2004). Project Lachesis: Parsing and modeling location histories. *International Conference on Geographic Information Science*, 106-124.

.. figure:: _static/stop_detection/lachesis_demo.png
   :target: source/lachesis_demo.html
   :align: center
   :width: 80%

   Lachesis stops. See the :doc:`full example <source/lachesis_demo>`.

.. _infostop:

Infostop
========

Infostop is a sequential algorithm followed by a network clustering step.
It first detects stops with ``detect_stops_labels``. Consecutive pings
within ``r1`` of the candidate stop's anchor point can form a stop. Stops whose
centroids are within ``r2`` of each other are linked in a network, and Infomap
clusters that network into recurring locations. Separate visits to the same
place share a ``location_cluster``.

This algorithm has the following parameters:

* ``r1``: Maximum distance from a ping to the anchor point of the candidate stop.
* ``r2``: Maximum distance between stop centroids for an Infomap graph edge.
* ``method``: Anchor point that defines the circular containment area in the
  first stage. Use ``'first'`` for the first ping, ``'centroid'`` for the running
  coordinate-wise mean, or ``'median'`` (the default) for the running
  coordinate-wise median.
* ``dur_min``: Minimum stop duration in minutes.
* ``dt_max``: Maximum time gap permitted between consecutive pings in a visit in minutes.

Distances use projected coordinate units or meters for longitude and latitude.

This implementation computes longitude medians without antimeridian wrapping
and builds a separate network for each user.

When attributing visits to places of interest such as buildings, use
``location_cluster`` as ``cluster_label`` rather than ``cluster``. All visits to a
recurring location then share one building, so a visit whose pings fall outside
the polygon still takes the building of the location's other visits. Pings outside
every location (``location_cluster == -1``) are ignored. With a ``user_id`` column,
each user's location clusters are attributed separately.

.. code-block:: python

   from nomad.visit_attribution.visit_attribution import point_in_polygon

   traj = traj.join(infostop_labels(traj, r1=20, r2=30, return_location_clusters=True, traj_cols=tc))
   traj['building_id'] = point_in_polygon(
       traj, buildings, method='majority', cluster_label='location_cluster',
       location_id='building_id', data_crs='EPSG:3857', traj_cols=tc,
   )

**Source:** Aslak, U., & Alessandretti, L. (2020). Infostop: Scalable stop-location detection in multi-user mobility data. *arXiv:2003.14370*.

.. figure:: _static/stop_detection/infostop_demo.png
   :target: source/infostop_demo.html
   :align: center
   :width: 80%

   Infostop stops, colored by location cluster. See the :doc:`full example <source/infostop_demo>`.
