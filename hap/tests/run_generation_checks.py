"""Dependency-light runner for environments where pytest is not installed."""
from test_data_generation_trajectory import (
    test_api_structured_contract_restricts_references_and_covers_relations,
    test_trajectory_orders_large_footprints_first,
    test_trajectory_states_add_exactly_one_object_per_step,
)
from test_hap100k_geometry import (
    test_conservative_sat_rejects_collision_and_accepts_free_translation,
    test_floor_object_touching_wall_translates_along_same_wall,
    test_perspective_camera_projects_look_target_to_image_center,
    test_support_plane_gaussian_projects_into_camera_coordinates,
    test_wall_mounted_target_is_excluded_without_object_support,
    test_support_classification_orders_floor_then_ceiling_then_object_surface,
)
from test_hap100k_pipeline_smoke import (
    test_phase1_writes_v2_pending_record_and_camera_aligned_assets,
)


def main():
    checks = [
        test_trajectory_states_add_exactly_one_object_per_step,
        test_trajectory_orders_large_footprints_first,
        test_api_structured_contract_restricts_references_and_covers_relations,
        test_conservative_sat_rejects_collision_and_accepts_free_translation,
        test_wall_mounted_target_is_excluded_without_object_support,
        test_support_classification_orders_floor_then_ceiling_then_object_surface,
        test_floor_object_touching_wall_translates_along_same_wall,
        test_perspective_camera_projects_look_target_to_image_center,
        test_support_plane_gaussian_projects_into_camera_coordinates,
        test_phase1_writes_v2_pending_record_and_camera_aligned_assets,
    ]
    for check in checks:
        check()
    print(f"GENERATION_CHECKS_OK count={len(checks)}")


if __name__ == "__main__":
    main()
