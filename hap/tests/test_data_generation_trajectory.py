from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import trimesh


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pretreatment.components.vlm_client import VLMClient  # noqa: E402
from pretreatment.data_generator import HeatmapDataGenerator  # noqa: E402


def _generator(order="footprint_desc"):
    generator = HeatmapDataGenerator.__new__(HeatmapDataGenerator)
    generator.trajectory_order = order
    return generator


def test_trajectory_states_add_exactly_one_object_per_step():
    scene = trimesh.Scene()
    objects = []
    for index in range(3):
        geom_name = f"obj_{index}"
        scene.add_geometry(trimesh.creation.box(), geom_name=geom_name)
        objects.append(SimpleNamespace(geom_name=geom_name, jid=str(index)))

    generator = _generator()
    before, after = generator._build_trajectory_scenes(scene, objects, step_index=1)

    assert set(scene.geometry) == {"obj_0", "obj_1", "obj_2"}
    assert set(before.geometry) == {"obj_0"}
    assert set(after.geometry) == {"obj_0", "obj_1"}


def test_trajectory_orders_large_footprints_first():
    objects = [
        SimpleNamespace(size=[0.5, 1.0, 0.5]),
        SimpleNamespace(size=[2.0, 1.0, 1.0]),
        SimpleNamespace(size=[1.0, 1.0, 1.0]),
    ]
    ordered = _generator()._order_trajectory_objects(objects)
    assert [obj.size for obj in ordered] == [
        [2.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.5, 1.0, 0.5],
    ]


def test_random_leaf_removal_keeps_support_dag_closed_and_reconstructs_parent_first():
    objects = [
        SimpleNamespace(geom_name=name, size=[1.0, 1.0, 1.0])
        for name in ("table", "book", "cup", "chair")
    ]
    parent_by_child = {
        "table": None,
        "book": "table",
        "cup": "book",
        "chair": None,
    }
    support_by_id = {
        name: (SimpleNamespace(support_object_id=parent), None)
        for name, parent in parent_by_child.items()
    }
    generator = _generator("support_dag_footprint_desc")

    for seed in range(32):
        selected = generator._select_support_closed_objects(
            objects,
            support_by_id,
            max_removable=3,
            rng=np.random.default_rng(seed),
        )
        selected_ids = [obj.geom_name for obj in selected]
        selected_set = set(selected_ids)
        for child, parent in parent_by_child.items():
            if parent in selected_set:
                assert child in selected_set
            if child in selected_set and parent in selected_set:
                assert selected_ids.index(parent) < selected_ids.index(child)


def test_camera_view_angle_is_measured_around_candidate_focus():
    focus = np.array([1.0, 0.5, 1.0])
    assert np.isclose(
        HeatmapDataGenerator._view_angle_degrees(
            focus + np.array([2.0, 0.0, 0.0]),
            focus + np.array([0.0, 0.0, 2.0]),
            focus,
        ),
        90.0,
    )
    assert np.isclose(
        HeatmapDataGenerator._view_angle_degrees(
            focus + np.array([2.0, 0.0, 0.0]),
            focus + np.array([-2.0, 0.0, 0.0]),
            focus,
        ),
        180.0,
    )


def test_api_structured_contract_restricts_references_and_covers_relations():
    spec = {
        "support": {"relation": "on", "reference_id": "room_floor"},
        "relations": [{"type": "near", "reference_id": "desk_1"}],
        "mentioned_reference_ids": ["room_floor", "desk_1"],
        "forbidden_reference_ids": ["lamp_2"],
    }
    valid = VLMClient._clean_structured_response(
        '{"instruction":"Please place the chair near the desk",'
        '"expressed_relations":[["on","room_floor"],["near","desk_1"]],'
        '"mentioned_reference_ids":["room_floor","desk_1"]}',
        spec,
    )
    assert valid["instruction"] == "Please place the chair near the desk."
    assert VLMClient._clean_structured_response(
        '{"instruction":"Please place the chair near the lamp",'
        '"expressed_relations":[["near","lamp_2"]],'
        '"mentioned_reference_ids":["lamp_2"]}',
        spec,
    ) is None

    client = VLMClient(backend="api", cache_enabled=False, api_image_size=512)
    prompt = client._build_structured_prompt(spec)
    assert "PLACEMENT_FACTS" in prompt
    assert "expressed_relations" in prompt

    image = np.zeros((256, 256, 3), dtype=np.uint8)
    assert client._image_data_url(image).startswith("data:image/png;base64,")
