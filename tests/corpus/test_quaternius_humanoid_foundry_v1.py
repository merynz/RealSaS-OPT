"""Quaternius metadata selection must never imply teacher or training admission."""
from __future__ import annotations

import unittest

from tools.corpus.quaternius_humanoid_foundry_v1 import (
    inferred_capabilities, provisional_role, selections, source_key,
)


def sample(pack, path, ext):
    return {
        "pack": pack, "relative_path": path, "extension": ext,
        "file_id": source_key(pack, path), "file_key": source_key(pack, path),
        "role_hint": provisional_role(pack, path),
        "auxiliary_name_hints": inferred_capabilities(path),
        "training_admission": False,
    }


class QuaterniusFoundryTests(unittest.TestCase):
    def test_source_key_has_path_and_pack_identity(self):
        self.assertNotEqual(source_key("animated_knight", "Knight.blend"),
                            source_key("rpg_characters", "Knight.blend"))
        self.assertNotEqual(source_key("animated_knight", "A/Knight.blend"),
                            source_key("animated_knight", "B/Knight.blend"))

    def test_transport_variants_are_one_provisional_asset(self):
        files = [sample("animated_knight", "KnightCharacter.fbx", ".fbx"),
                 sample("animated_knight", "KnightCharacter.blend", ".blend")]
        rows = selections(files)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["preferred_path"], "KnightCharacter.blend")
        self.assertFalse(rows[0]["subject_count_verified"])
        self.assertFalse(rows[0]["training_admission"])
        self.assertFalse(rows[0]["skeleton_qualified"])
        self.assertFalse(rows[0]["motion_qualified"])

    def test_equipment_not_counted_as_humanoid(self):
        self.assertEqual(provisional_role("animated_knight", "Katana.blend"),
                         "AUXILIARY_PART_CANDIDATE")
        self.assertEqual(provisional_role("animated_knight", "KnightCharacter.blend"),
                         "HUMANOID_STRUCTURE_REVIEW")

    def test_morphology_is_review_not_rejection(self):
        self.assertEqual(provisional_role("animated_monster", "Skeleton.fbx"),
                         "MORPHOLOGY_REVIEW")
        self.assertEqual(provisional_role("farm_animal", "Cow.blend"),
                         "OUT_OF_SCOPE_MAIN_MORPHOLOGY_REVIEW")

    def test_garment_kept_separate(self):
        self.assertEqual(provisional_role("modular_outfits_fantasy", "Cloak.glb"),
                         "GARMENT_PART_CANDIDATE")
        self.assertIn("cape_cloak", inferred_capabilities("Cloak_03.glb"))
        self.assertIn("wing", inferred_capabilities("Feather_Wing.blend"))

    def test_different_subject_folders_not_merged(self):
        files = [sample("rpg_characters", "Characters/A/glTF/scene.gltf", ".gltf"),
                 sample("rpg_characters", "Characters/B/glTF/scene.gltf", ".gltf")]
        self.assertEqual(len(selections(files)), 2)


if __name__ == "__main__":
    unittest.main()
