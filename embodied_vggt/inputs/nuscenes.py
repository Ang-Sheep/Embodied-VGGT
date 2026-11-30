"""Read camera sequences from nuScenes metadata."""

from __future__ import annotations

import json

from embodied_vggt.inputs.sequence import Frame, Sequence, select_names


def read_table(directory, name):
    path = directory / f"{name}.json"
    rows = json.loads(path.read_text())
    table = {row["token"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate tokens in {path}")
    return table


def nuscenes_sequences(args):
    meta = args.root / args.version
    scenes = read_table(meta, "scene")
    samples = read_table(meta, "sample")
    sensors = read_table(meta, "sensor")
    calibrated = read_table(meta, "calibrated_sensor")
    data = read_table(meta, "sample_data")
    by_name = {scene["name"]: token for token, scene in scenes.items()}
    selected = select_names(by_name, args.sequences)
    grouped = {by_name[name]: [] for name in selected}
    for row in data.values():
        channel = sensors[calibrated[row["calibrated_sensor_token"]]["sensor_token"]][
            "channel"
        ]
        scene_token = samples[row["sample_token"]]["scene_token"]
        if channel == args.camera and scene_token in grouped:
            grouped[scene_token].append(row)
    result = []
    for name in selected:
        rows = sorted(grouped[by_name[name]], key=lambda row: row["timestamp"])
        for previous, current in zip(rows, rows[1:]):
            if (
                previous["timestamp"] >= current["timestamp"]
                or previous["next"] != current["token"]
                or current["prev"] != previous["token"]
            ):
                raise ValueError(f"Broken camera frame chain in {name}: {args.camera}")
        frames = tuple(
            Frame((args.root / row["filename"]).resolve(), row["timestamp"])
            for row in rows
        )
        result.append(Sequence(name, frames))
    return result
