"""Build deterministic structured placement instructions from final geometry."""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .perspective_renderer import CameraSpec
from .support_resolver import SupportPlane


class RelationStructurer:
    def __init__(self, near_distance_m: float = 1.5, max_relations: int = 2):
        self.near_distance_m = float(near_distance_m)
        self.max_relations = max(1, int(max_relations))

    @staticmethod
    def _category(obj) -> str:
        value = getattr(obj, "desc", "") or getattr(obj, "model_id", "") or "object"
        return " ".join(str(value).strip().split())[:80]

    def build(
        self,
        target,
        final_anchor_world_xyz: Sequence[float],
        support: SupportPlane,
        visible_objects: Iterable,
        forbidden_object_ids: Iterable[str],
        camera: CameraSpec,
    ) -> dict:
        anchor = np.asarray(final_anchor_world_xyz, dtype=np.float64)
        support_reference = support.support_object_id or support.surface_id
        visible_objects = list(visible_objects)
        references = []
        for obj in visible_objects:
            if obj.geom_name in {target.geom_name, support_reference}:
                continue
            position = np.asarray(obj.pos, dtype=np.float64)
            distance = float(np.linalg.norm((position - anchor)[[0, 2]]))
            references.append((distance, obj, position))
        references.sort(key=lambda item: item[0])

        relations: List[dict] = []
        mentioned: List[str] = [support_reference]
        if references:
            distance, obj, position = references[0]
            relation = "near" if distance <= self.near_distance_m else "closest_to"
            confidence = float(np.clip(1.0 - distance / max(self.near_distance_m * 3, 1e-6), 0.55, 0.99))
            relations.append({
                "type": relation,
                "reference_id": obj.geom_name,
                "reference_category": self._category(obj),
                "frame": "world",
                "confidence": confidence,
            })
            mentioned.append(obj.geom_name)

        if len(references) > 1 and len(relations) < self.max_relations:
            _, obj, position = references[1]
            points, depths = camera.project(np.vstack((anchor, position)))
            if np.all(depths > 0):
                delta_u = float(points[0, 0] - points[1, 0])
                if abs(delta_u) >= 8.0:
                    relations.append({
                        "type": "right_of" if delta_u > 0 else "left_of",
                        "reference_id": obj.geom_name,
                        "reference_category": self._category(obj),
                        "frame": "camera",
                        "confidence": float(np.clip(abs(delta_u) / 80.0, 0.6, 0.98)),
                    })
                    mentioned.append(obj.geom_name)

        if support.type == "wall" and len(relations) < self.max_relations:
            relations.append({
                "type": "against",
                "reference_id": support.surface_id,
                "reference_category": "wall",
                "frame": "world",
                "confidence": 1.0,
            })
            mentioned.append(support.surface_id)

        return {
            "target": {
                "instance_id": target.geom_name,
                "category": self._category(target),
                "attributes": [],
            },
            "support": {
                "relation": "against" if support.type == "wall" else ("attached_to" if support.type == "ceiling" else "on"),
                "type": support.type,
                "reference_id": support_reference,
            },
            "relations": relations[:self.max_relations],
            "room_region": "near_wall" if support.type == "wall" else "support_region",
            "mentioned_reference_ids": list(dict.fromkeys(mentioned)),
            "forbidden_reference_ids": list(dict.fromkeys(forbidden_object_ids)),
            "visible_reference_ids": [obj.geom_name for obj in visible_objects],
        }
