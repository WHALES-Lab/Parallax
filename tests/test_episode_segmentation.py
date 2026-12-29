from __future__ import annotations

import unittest

from core.episode_segmentation import (
    link_observations_to_episodes,
    segment_contextual_events,
    selection_similarity,
)


class EpisodeSegmentationTests(unittest.TestCase):
    def context(self, index: int, **updates):
        value = {
            "event_id": f"E-{index}",
            "timestamp": f"2026-08-22T10:00:{index:02d}",
            "action": "annotation_changed",
            "session_id": "S-1",
            "workflow_stage": "close_reading",
            "operation_family": "paper_reading",
            "identity_scope": "paper",
            "identity": "P001",
            "identity_hard_boundary": True,
            "standalone": False,
        }
        value.update(updates)
        return value

    def test_unambiguous_missing_identity_is_inherited(self) -> None:
        contexts = [
            self.context(1),
            self.context(2, identity=""),
            self.context(3),
        ]
        segments = segment_contextual_events(contexts)

        self.assertEqual(len(segments), 1)
        middle = segments[0]["contexts"][1]
        self.assertEqual(middle["identity"], "P001")
        self.assertEqual(middle["identity_status"], "inherited_from_adjacent_context")

    def test_ambiguous_missing_identity_is_not_inherited(self) -> None:
        contexts = [
            self.context(1, identity="P001"),
            self.context(2, identity=""),
            self.context(3, identity="P002"),
        ]
        segments = segment_contextual_events(contexts)

        self.assertEqual(segments[0]["contexts"][1].get("identity"), "")
        assigned = [
            context["event_id"]
            for segment in segments
            for context in segment["contexts"]
        ]
        self.assertEqual(assigned, ["E-1", "E-2", "E-3"])
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(len(segments), 2)

    def test_explicit_checkpoint_is_a_hard_boundary(self) -> None:
        contexts = [self.context(1), self.context(8)]
        segments = segment_contextual_events(
            contexts,
            external_boundary_timestamps=["2026-08-22T10:00:05"],
        )

        self.assertEqual(len(segments), 2)
        self.assertIn("explicit_checkpoint", segments[1]["opening_boundary"]["reasons"])

    def test_workflow_transition_is_a_hard_boundary(self) -> None:
        contexts = [
            self.context(1, workflow_stage="close_reading"),
            self.context(2, workflow_stage="synthesis"),
        ]
        segments = segment_contextual_events(contexts)

        self.assertEqual(len(segments), 2)
        self.assertIn("workflow_stage_changed", segments[1]["opening_boundary"]["reasons"])

    def test_stable_selection_similarity_controls_boundary(self) -> None:
        compatible = {frozenset(("filter_selection", "cluster_exploration"))}
        contexts = [
            self.context(
                1,
                operation_family="cluster_exploration",
                identity_scope="graph",
                identity="graph-a",
                selection_stable=True,
                selection_ids=["a", "b", "c"],
            ),
            self.context(
                2,
                operation_family="cluster_exploration",
                identity_scope="graph",
                identity="graph-a",
                selection_stable=False,
                selection_ids=[],
                action="node_hovered",
            ),
            self.context(
                3,
                operation_family="cluster_exploration",
                identity_scope="graph",
                identity="graph-a",
                selection_stable=True,
                selection_ids=["x", "y"],
                previous_stable_selection_ids=["a", "b", "c"],
            ),
        ]
        segments = segment_contextual_events(contexts, compatible_families=compatible)

        self.assertEqual(len(segments), 2)
        self.assertIn("stable_selection_changed", segments[1]["opening_boundary"]["reasons"])
        self.assertEqual(selection_similarity(["a", "b", "c"], ["a", "b"]), 2 / 3)

    def test_semantic_observation_links_to_episode_provenance(self) -> None:
        observations = [{"observation_id": "SO-1", "evidence_event_ids": ["E-2"]}]
        episodes = [{"episode_id": "EP-1", "event_ids": ["E-1", "E-2"]}]

        linked = link_observations_to_episodes(observations, episodes)

        self.assertEqual(linked[0]["event_refs"], ["E-2"])
        self.assertEqual(linked[0]["episode_refs"], ["EP-1"])


if __name__ == "__main__":
    unittest.main()
