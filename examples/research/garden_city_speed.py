"""Measure simulated street speeds on the original and redesigned Garden City grids.

Run this script to write garden_city_speed.csv in the working directory.
The slow and usual walking speeds come from Murtagh et al.
(https://pubmed.ncbi.nlm.nih.gov/33030707/). The pause probability is exploratory.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import nomad.data as data
from nomad.city_gen import City
from nomad.traj_gen import Agent


def measure_street_speed(
    city, home, workplace, dt, street_speed, street_still_prob, seed
):
    # The same home–workplace–home schedule on both maps, with different street layouts.
    destination_diary = pd.DataFrame(
        {
            "location": [home, workplace, home],
            "datetime": pd.date_range(
                "2024-06-01 08:00-04:00", periods=3, freq="60min"
            ),
            "duration": 60,
        }
    )
    agent = Agent(
        identifier="walk",
        city=city,
        home=home,
        workplace=workplace,
        street_speed=street_speed,
        street_still_prob=street_still_prob,
    )
    agent.generate_trajectory(
        destination_diary=destination_diary, dt=dt, seed=seed, step_seed=seed
    )
    xy = agent.trajectory[["x", "y"]].to_numpy()
    street_graph = city.get_street_graph()
    on_street = np.array(
        [tuple(cell) in street_graph for cell in np.floor(xy).astype(int)]
    )
    # Each diary interval includes its first tick and excludes its end time.
    step_end_times = agent.trajectory.timestamp.to_numpy()[1:]
    is_travel = np.zeros(len(step_end_times), dtype=bool)
    for row in agent.diary[agent.diary.location.isna()].itertuples():
        is_travel |= (step_end_times >= row.timestamp) & (
            step_end_times < row.timestamp + round(row.duration * 60)
        )
    step_distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)[
        is_travel & on_street[:-1] & on_street[1:]
    ]
    return {
        "block_side_length_m": city.block_side_length,
        "dt_min": dt,
        "street_speed_cells_per_min": street_speed,
        "street_still_prob": street_still_prob,
        "seed": seed,
        "n_street_steps": len(step_distances),
        "mean_street_speed_m_per_s": step_distances.mean()
        * city.block_side_length
        / (dt * 60)
        if len(step_distances)
        else np.nan,
        "itinerary_completed": agent.diary.location.dropna().tolist()
        == destination_diary.location.tolist(),
    }


def main():
    """Run each setting for 20 seeds and summarize the per-trajectory means."""
    rows = []
    for path, home, workplace in [
        (Path(data.__file__).parent / "garden-city.gpkg", "h-x14-y11", "w-x17-y8"),
        (Path(__file__).with_name("garden-city-revamp.gpkg"), "h-x20-y21", "w-x10-y43"),
    ]:
        city = City.from_geopackage(path)
        street_graph = city.get_street_graph()
        assert nx.is_connected(street_graph)
        assert all(
            (b.door_cell_x, b.door_cell_y) in street_graph
            for b in city.buildings_gdf.itertuples()
        )
        city.compute_shortest_paths(callable_only=True)
        cases = [(3.33, 0)]
        if city.block_side_length == 5:
            slow = 0.82 * 60 / city.block_side_length
            usual = 1.31 * 60 / city.block_side_length
            cases += [(1.67, 0), (3.33, 0.1), (slow, 0), (slow, 0.1), (usual, 0)]
        for dt in [0.2, 1]:
            for street_speed, street_still_prob in cases:
                for seed in range(20):
                    rows.append(
                        measure_street_speed(
                            city,
                            home,
                            workplace,
                            dt,
                            street_speed,
                            street_still_prob,
                            seed,
                        )
                    )
    results = pd.DataFrame(rows)
    results.to_csv("garden_city_speed.csv", index=False)
    print(
        results.groupby(
            [
                "block_side_length_m",
                "dt_min",
                "street_speed_cells_per_min",
                "street_still_prob",
            ]
        )
        .agg(
            median_street_speed_m_per_s=("mean_street_speed_m_per_s", "median"),
            n_measured_trajectories=("mean_street_speed_m_per_s", "count"),
            n_street_steps=("n_street_steps", "sum"),
            n_completed_trajectories=("itinerary_completed", "sum"),
        )
        .round(3)
    )


if __name__ == "__main__":
    main()
