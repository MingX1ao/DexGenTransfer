# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
"""RoboDex physics settings for the mobile-base strawberry demonstrations."""

from mani_skill.utils.structs.types import (
    DefaultMaterialsConfig,
    GPUMemoryConfig,
    SceneConfig,
    SimConfig,
)



def make_sim_config() -> SimConfig:
    return SimConfig(
        spacing=5.0,
        sim_freq=400,
        control_freq=20,
        scene_config=SceneConfig(
            gravity=[0.0, 0.0, -9.81],
            solver_position_iterations=24,
            solver_velocity_iterations=8,
            contact_offset=0.001,
            rest_offset=0.0,
            bounce_threshold=2.0,
            sleep_threshold=0.0,
            enable_pcm=True,
            enable_tgs=True,
            enable_ccd=False,
            enable_enhanced_determinism=True,
            enable_friction_every_iteration=True,
        ),
        default_materials_config=DefaultMaterialsConfig(
            static_friction=0.3,
            dynamic_friction=0.3,
            restitution=0.0,
        ),
        gpu_memory_config=GPUMemoryConfig(
            max_rigid_contact_count=2**20,
            max_rigid_patch_count=2**19,
            found_lost_pairs_capacity=2**25,
        ),
    )
