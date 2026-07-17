from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import trimesh


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pretreatment.components.vlm_client import VLMClient
from pretreatment.data_generator import HeatmapDataGenerator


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


def test_api_description_contract_and_prompt_restrict_future_references():
    valid = VLMClient._clean_api_description(
        "Please place the chair beside the desk near the wall"
    )
    assert valid == "Please place the chair beside the desk near the wall."
    assert VLMClient._clean_api_description("The chair goes by the desk.") is None

    client = VLMClient(
        backend="api",
        cache_enabled=False,
        api_image_size=512,
    )
    prompt = client._build_prompt("chair")
    assert "already visible in Image 1" in prompt
    assert "hidden/future objects" in prompt

    image = np.zeros((1024, 1024, 3), dtype=np.uint8)
    assert client._image_data_url(image).startswith("data:image/png;base64,")
