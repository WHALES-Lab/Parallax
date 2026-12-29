import csv
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest.mock import patch

from network.university_patent_dataset import (
    CPC_SECTION_COLORS,
    EDGE_RELATION_COLORS,
    EDGE_RELATION_OPACITY,
    MULTIPLEX_EDGE_COLUMNS,
    OPENALEX_DOMAIN_COLORS,
    OVERVIEW_NODE_SIZE_MAX,
    OVERVIEW_NODE_SIZE_MIN,
    PatentsViewClient,
    authorship_flags,
    bounded_region_positions,
    build_paper_citation_edges,
    normalize_cpc_group,
    normalized_raw_citation_count,
    compact_openalex_id,
    overview_node_sizes,
    overview_rows,
    output_validation,
    paper_category_graph_rows,
    paper_citation_edge,
    paper_record,
    patent_citation_edge,
    patent_number_key,
    read_cpc_table,
    scan_patent_citations,
    scan_reliance,
    semantic_band_positions,
    select_top_fraction,
    topology_clustered_positions,
    write_gexf,
    write_csv,
    write_citation_only_gexf,
    write_overview_gexf,
    write_paper_category_gexf,
)


def work(
    work_id: str,
    position: str,
    institution_id: str,
    *,
    percentile: float = 0.9,
) -> dict:
    return {
        "id": f"https://openalex.org/{work_id}",
        "display_name": f"Paper {work_id}",
        "publication_year": 2020,
        "cited_by_count": 10,
        "citation_normalized_percentile": {"value": percentile},
        "primary_topic": {
            "display_name": "Topic",
            "field": {"display_name": "Field"},
        },
        "authorships": [
            {
                "author_position": position,
                "author": {"display_name": "Researcher"},
                "institutions": [
                    {
                        "id": f"https://openalex.org/{institution_id}",
                        "lineage": [f"https://openalex.org/{institution_id}"],
                    }
                ],
            }
        ],
    }


class UniversityPatentDatasetTests(unittest.TestCase):
    def test_semantic_palettes_have_unique_well_separated_colors(self):
        colors = [
            value
            for palette in (OPENALEX_DOMAIN_COLORS, CPC_SECTION_COLORS)
            for key, value in palette.items()
            if key != "Unknown"
        ]
        self.assertEqual(len(colors), len(set(colors)))

        rgb = lambda value: tuple(
            int(value.lstrip("#")[index : index + 2], 16)
            for index in (0, 2, 4)
        )
        minimum_distance = min(
            math.dist(rgb(left), rgb(right))
            for index, left in enumerate(colors)
            for right in colors[index + 1 :]
        )
        self.assertGreaterEqual(minimum_distance, 60.0)

    def test_citation_relation_colors_are_unique_and_visible(self):
        self.assertEqual(
            len(EDGE_RELATION_COLORS), len(set(EDGE_RELATION_COLORS.values()))
        )
        self.assertTrue(
            all(0.5 <= opacity <= 0.75 for opacity in EDGE_RELATION_OPACITY.values())
        )

    def test_bounded_region_layout_is_deterministic_and_ignores_cross_edges(self):
        node_ids = ["a", "b", "c", "d"]
        intra_edges = [
            {"source": "a", "target": "b", "weight": 3.0},
            {"source": "b", "target": "c", "weight": 1.0},
            {"source": "c", "target": "d", "weight": 2.0},
        ]
        bounds = (-1100.0, -300.0, -800.0, 800.0)

        expected = bounded_region_positions(node_ids, intra_edges, bounds)
        with_cross_edge = bounded_region_positions(
            node_ids,
            [*intra_edges, {"source": "a", "target": "outside", "weight": 99.0}],
            bounds,
        )

        self.assertEqual(expected, with_cross_edge)
        self.assertTrue(all(-1100.0 <= x <= -300.0 for x, _ in expected.values()))
        self.assertGreater(len({round(x, 3) for x, _ in expected.values()}), 1)

    def test_compact_openalex_id_adds_work_prefix_to_reliance_numeric_id(self):
        self.assertEqual(compact_openalex_id("3066", "W"), "W3066")
        self.assertEqual(
            compact_openalex_id("https://openalex.org/W3066", "W"), "W3066"
        )

    def test_patent_number_key_removes_country_and_kind_code(self):
        self.assertEqual(patent_number_key("us-10494607-b2"), "10494607")
        self.assertEqual(patent_number_key("US-D123456-S1"), "d123456")
        self.assertEqual(patent_number_key("5664589"), "5664589")

    def test_cpc_group_preserves_finest_exact_level(self):
        self.assertEqual(normalize_cpc_group("A61P35/00"), "A61P35/00")
        self.assertEqual(normalize_cpc_group("g06f 3/01"), "G06F3/01")
        self.assertEqual(normalize_cpc_group("G02B6/3652"), "G02B6/3652")
        self.assertEqual(normalize_cpc_group("invalid"), "")

    def test_cpc_table_orders_exact_groups_by_sequence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cpc.tsv"
            path.write_text(
                "patent_id\tcpc_sequence\tcpc_group\n"
                "123\t4\tG06F3/01\n"
                "123\t1\tG02B6/3652\n"
                "123\t2\tG02B6/3652\n",
                encoding="utf-8",
            )
            mapping = read_cpc_table(path, {"123"})
        self.assertEqual(mapping["123"], ["G02B6/3652", "G06F3/01"])

    def test_first_or_last_author_is_required(self):
        eligible = work("W1", "first", "I136199984")
        middle = work("W2", "middle", "I136199984")
        self.assertTrue(
            authorship_flags(eligible, "I136199984")["first_author_match"]
        )
        self.assertIsNotNone(paper_record(eligible, "harvard"))
        self.assertIsNone(paper_record(middle, "harvard"))

    def test_lineage_scope_is_explicit(self):
        child = work("W1", "last", "ICHILD")
        child["authorships"][0]["institutions"][0]["lineage"].append(
            "https://openalex.org/I136199984"
        )
        self.assertFalse(
            authorship_flags(child, "I136199984", scope="exact")["eligible"]
        )
        self.assertTrue(
            authorship_flags(child, "I136199984", scope="lineage")["eligible"]
        )

    def test_top_fraction_is_deterministic(self):
        papers = [
            {
                "openalex_id": "W1",
                "citation_normalized_percentile": 0.1,
                "cited_by_count": 5,
            },
            {
                "openalex_id": "W2",
                "citation_normalized_percentile": 0.9,
                "cited_by_count": 3,
            },
            {
                "openalex_id": "W3",
                "citation_normalized_percentile": 0.8,
                "cited_by_count": 8,
            },
        ]
        self.assertEqual(
            [row["openalex_id"] for row in select_top_fraction(papers, 34)],
            ["W2", "W3"],
        )

    def test_reliance_scan_filters_ids_and_confidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pcs.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["reftype", "confscore", "oaid", "patent", "wherefound"]
                )
                writer.writerow(
                    ["app", "10", "3066", "us-10494607-b2", "frontonly"]
                )
                writer.writerow(["exam", "3", "3066", "us-2-a1", "bodyonly"])
                writer.writerow(["app", "10", "9999", "us-3-a1", "both"])
            edges, stats = scan_reliance(path, {"W3066"}, min_confidence=4)
            self.assertEqual(len(edges), 1)
            self.assertEqual(edges[0]["target"], "W3066")
            self.assertEqual(edges[0]["source"], "us10494607b2")
            self.assertEqual(edges[0]["patent_number"], "10494607")
            self.assertEqual(stats["rows_scanned"], 3)

    def test_gexf_has_directed_patent_to_paper_edge(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "graph.gexf"
            papers = [
                {
                    "openalex_id": "W3066",
                    "title": "Paper",
                    "school": "harvard",
                    "field": "Medicine",
                    "cited_by_count": 10,
                }
            ]
            edges = [
                {
                    "source": "us10494607b2",
                    "target": "W3066",
                    "reference_type": "app",
                    "confidence": 10,
                    "where_found": "frontonly",
                }
            ]
            write_gexf(path, papers, edges)
            root = ET.parse(path).getroot()
            edge = next(
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "edge"
            )
            self.assertEqual(edge.attrib["source"], "patent:us10494607b2")
            self.assertEqual(edge.attrib["target"], "paper:W3066")

    def test_overview_fractionally_weights_multilabel_patents(self):
        papers = [
            {
                "openalex_id": "W1",
                "topic_id": "T1",
                "topic": "Cancer therapeutics",
                "domain": "Health Sciences",
            },
            {
                "openalex_id": "W3",
                "topic_id": "T1",
                "topic": "Cancer therapeutics",
                "domain": "Health Sciences",
            },
            {
                "openalex_id": "W2",
                "topic_id": "T1",
                "topic": "Cancer therapeutics",
                "domain": "Health Sciences",
            },
        ]
        patents = [
            {
                "patent_id": "us1",
                "cpc": '["A61P35/00", "G01N33/00"]',
                "primary_cpc_group": "A61P35/00",
            },
            {"patent_id": "us2", "cpc": '["A61P35/00"]'},
            {"patent_id": "us3", "cpc": '["A61P35/00"]'},
        ]
        edges = [
            {"source": "us1", "target": "W1"},
            {"source": "us2", "target": "W2"},
        ]
        nodes, overview_edges, stats = overview_rows(
            papers, patents, edges, school="harvard", min_edge_count=1
        )
        edge_by_target = {row["target"]: row for row in overview_edges}
        self.assertEqual(edge_by_target["technology:A61P35/00"]["fractional_weight"], 2.0)
        self.assertEqual(stats["classified_raw_edges"], 2)
        self.assertEqual(
            {row["node_type"] for row in nodes},
            {"science_topic", "cpc_group"},
        )
        science = next(row for row in nodes if row["node_type"] == "science_topic")
        technology = next(row for row in nodes if row["node_type"] == "cpc_group")
        self.assertEqual(science["semantic_group"], "Health Sciences")
        self.assertEqual(technology["semantic_group"], technology["label"][0])
        self.assertEqual(science["label_priority"], 1)
        self.assertEqual(technology["label_priority"], 1)
        self.assertEqual(science["paper_count"], 3)
        self.assertEqual(science["patent_count"], 0)
        self.assertEqual(technology["paper_count"], 0)
        self.assertEqual(technology["patent_count"], 3)
        self.assertIn("3 papers", science["hover_label"])
        self.assertIn("OpenAlex topic T1", science["hover_label"])
        self.assertIn("3 patents", technology["hover_label"])
        self.assertIn("Human necessities", technology["hover_label"])

    def test_overview_edge_weight_log_scales_raw_citation_pairs(self):
        low = normalized_raw_citation_count(1, 100)
        medium = normalized_raw_citation_count(10, 100)
        high = normalized_raw_citation_count(100, 100)

        self.assertGreater(medium, low)
        self.assertGreater(high, medium)
        self.assertEqual(high, 1.0)

    def test_overview_node_size_uses_document_count_not_citations(self):
        nodes = [
            {
                "id": "science:small",
                "node_type": "science_topic",
                "paper_count": 1,
                "patent_count": 0,
                "raw_link_count": 100,
            },
            {
                "id": "science:large",
                "node_type": "science_topic",
                "paper_count": 20,
                "patent_count": 0,
                "raw_link_count": 1,
            },
            {
                "id": "technology:small",
                "node_type": "cpc_group",
                "paper_count": 0,
                "patent_count": 2,
                "raw_link_count": 80,
            },
            {
                "id": "technology:large",
                "node_type": "cpc_group",
                "paper_count": 0,
                "patent_count": 12,
                "raw_link_count": 1,
            },
        ]

        sizes = overview_node_sizes(nodes)

        self.assertGreater(sizes["science:large"], sizes["science:small"])
        self.assertGreater(sizes["technology:large"], sizes["technology:small"])
        self.assertEqual(min(sizes.values()), OVERVIEW_NODE_SIZE_MIN)
        self.assertEqual(sizes["science:large"], OVERVIEW_NODE_SIZE_MAX)
        self.assertEqual(sizes["technology:large"], OVERVIEW_NODE_SIZE_MAX)

    def test_overview_gexf_preserves_edge_weight(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "overview.gexf"
            nodes = [
                {
                    "id": "science:T1",
                    "label": "Cancer therapeutics",
                    "node_type": "science_topic",
                    "school": "harvard",
                    "classification": "T1",
                    "topic_id": "T1",
                    "cpc_group": "",
                    "semantic_group": "Health Sciences",
                    "domain": "Health Sciences",
                    "cpc_section": "",
                    "fractional_weight": 2.0,
                    "raw_link_count": 3,
                    "paper_count": 2,
                    "patent_count": 3,
                },
                {
                    "id": "technology:A61P35/00",
                    "label": "A61P35/00",
                    "node_type": "cpc_group",
                    "school": "harvard",
                    "classification": "A61P35/00",
                    "topic_id": "",
                    "cpc_group": "A61P35/00",
                    "semantic_group": "A",
                    "domain": "",
                    "cpc_section": "A",
                    "fractional_weight": 2.0,
                    "raw_link_count": 3,
                    "paper_count": 2,
                    "patent_count": 3,
                },
            ]
            edges = [
                {
                    "source": "science:T1",
                    "target": "technology:A61P35/00",
                    "fractional_weight": 2.0,
                    "raw_link_count": 3,
                    "paper_count": 2,
                    "patent_count": 3,
                }
            ]
            write_overview_gexf(path, nodes, edges)
            root = ET.parse(path).getroot()
            node_attribute_ids = [
                element.attrib["id"]
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "attribute"
                and element.attrib.get("id")
                in {
                    "node_type",
                    "full_title",
                    "authors",
                    "label_priority",
                    "school",
                    "classification",
                    "topic_id",
                    "cpc_group",
                    "semantic_group",
                    "domain",
                    "cpc_section",
                }
            ]
            self.assertEqual(
                len(node_attribute_ids), len(set(node_attribute_ids))
            )
            edge = next(
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "edge"
            )
            self.assertEqual(edge.attrib["weight"], "1.0")
            edge_color = next(
                child
                for child in edge
                if child.tag.rsplit("}", 1)[-1] == "color"
            )
            self.assertEqual(
                float(edge_color.attrib["a"]),
                EDGE_RELATION_OPACITY["patent_paper"],
            )
            edge_thickness = next(
                child
                for child in edge
                if child.tag.rsplit("}", 1)[-1] == "thickness"
            )
            self.assertEqual(float(edge_thickness.attrib["value"]), 6.0)
            edge_values = {
                value.attrib["for"]: value.attrib["value"]
                for value in edge.iter()
                if value.tag.rsplit("}", 1)[-1] == "attvalue"
            }
            self.assertEqual(edge_values["fractional_weight"], "2.0")
            node_colors = [
                tuple(child.attrib.get(key) for key in ("r", "g", "b"))
                for node in root.iter()
                if node.tag.rsplit("}", 1)[-1] == "node"
                for child in node
                if child.tag.rsplit("}", 1)[-1] == "color"
            ]
            self.assertEqual(len(set(node_colors)), 2)
            positions = [
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "position"
            ]
            sizes = [
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "size"
            ]
            self.assertEqual(len(positions), 2)
            self.assertEqual(len(sizes), 2)
            self.assertTrue(
                all(
                    float(item.attrib["value"]) == OVERVIEW_NODE_SIZE_MAX
                    for item in sizes
                )
            )
            self.assertNotEqual(positions[0].attrib["x"], positions[1].attrib["x"])

    def test_semantic_bands_keep_groups_in_separate_vertical_regions(self):
        identifiers = ["a1", "a2", "b1", "b2"]
        positions = semantic_band_positions(
            identifiers,
            [],
            (-100.0, 100.0, -200.0, 200.0),
            {"a1": "A", "a2": "A", "b1": "B", "b2": "B"},
            ["A", "B"],
        )

        a_y = [positions[identifier][1] for identifier in ("a1", "a2")]
        b_y = [positions[identifier][1] for identifier in ("b1", "b2")]
        self.assertGreater(min(a_y), max(b_y))

    def test_semantic_bands_resolve_node_radius_collisions(self):
        identifiers = ["a1", "a2", "a3", "a4"]
        radii = {identifier: 20.0 for identifier in identifiers}
        positions = semantic_band_positions(
            identifiers,
            [],
            (-140.0, 140.0, -100.0, 100.0),
            {identifier: "A" for identifier in identifiers},
            ["A"],
            node_radii=radii,
        )

        for left_index, left in enumerate(identifiers):
            for right in identifiers[left_index + 1 :]:
                self.assertGreaterEqual(
                    math.dist(positions[left], positions[right]),
                    radii[left] + radii[right] + 5.9,
                )

    def test_citation_layout_uses_irregular_field_without_isolate_halo(self):
        identifiers = ["a", "b", "c", "d", "isolated"]
        edges = [
            paper_citation_edge("a", "b"),
            paper_citation_edge("b", "c"),
            paper_citation_edge("c", "a"),
            paper_citation_edge("c", "d"),
        ]
        positions, clusters, roles, layout = topology_clustered_positions(
            identifiers,
            edges,
            {identifier: 5.0 for identifier in identifiers},
        )
        self.assertEqual(len(positions), len(identifiers))
        self.assertEqual(clusters["isolated"], "isolate")
        self.assertEqual(roles["isolated"], "isolate_background")
        self.assertEqual(len({clusters[item] for item in ("a", "b", "c", "d")}), 1)
        self.assertEqual(layout["strategy"], "irregular_topology_cluster_field")
        self.assertEqual(
            layout["isolate_placement"], "diffuse_irregular_background"
        )
        self.assertGreater(layout["field_aspect_ratio"], 1.0)
        self.assertFalse(layout["node_collision_prevention"])
        self.assertFalse(layout["scientific_community_claim"])

    def test_citation_cluster_field_has_wide_non_radial_extent(self):
        identifiers = [f"n{index}" for index in range(24)]
        edges = [
            paper_citation_edge(f"n{index}", f"n{index + 1}")
            for index in range(0, 24, 2)
        ]
        positions, _, _, layout = topology_clustered_positions(
            identifiers,
            edges,
            {identifier: 5.0 for identifier in identifiers},
        )
        xs = [position[0] for position in positions.values()]
        ys = [position[1] for position in positions.values()]
        self.assertGreater(max(xs) - min(xs), max(ys) - min(ys))
        self.assertEqual(
            layout["forceatlas_anchor_strategy"],
            "isolates_only",
        )

    def test_citation_only_gexf_includes_isolates_and_one_relation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "papers.gexf"
            papers = [
                {
                    "openalex_id": "W1",
                    "title": "One",
                    "domain": "Health Sciences",
                    "school": "harvard",
                    "matched_authors": ["Ada Author", "Ben Researcher"],
                    "cited_by_count": 100,
                },
                {
                    "openalex_id": "W2",
                    "title": "Two",
                    "domain": "Health Sciences",
                    "school": "harvard",
                    "cited_by_count": 25,
                },
                {
                    "openalex_id": "W3",
                    "title": "Isolate",
                    "domain": "Social Sciences",
                    "school": "harvard",
                    "cited_by_count": 1000,
                },
            ]
            stats = write_citation_only_gexf(
                path,
                "paper",
                papers,
                [paper_citation_edge("W1", "W2")],
            )
            root = ET.parse(path).getroot()
            nodes = [
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "node"
            ]
            edges = [
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "edge"
            ]
            paper_one = next(node for node in nodes if node.attrib["id"] == "paper:W1")
            paper_isolate = next(
                node for node in nodes if node.attrib["id"] == "paper:W3"
            )
            first_values = {
                value.attrib["for"]: value.attrib["value"]
                for value in paper_one
                if value.tag.rsplit("}", 1)[-1] == "attvalues"
                for value in value
            }
            isolate_values = {
                value.attrib["for"]: value.attrib["value"]
                for value in paper_isolate
                if value.tag.rsplit("}", 1)[-1] == "attvalues"
                for value in value
            }
            first_color = next(
                value
                for value in paper_one
                if value.tag.rsplit("}", 1)[-1] == "color"
            )
            isolate_color = next(
                value
                for value in paper_isolate
                if value.tag.rsplit("}", 1)[-1] == "color"
            )
            first_size = next(
                value
                for value in paper_one
                if value.tag.rsplit("}", 1)[-1] == "size"
            )
            isolate_size = next(
                value
                for value in paper_isolate
                if value.tag.rsplit("}", 1)[-1] == "size"
            )
        self.assertEqual(stats["nodes"], 3)
        self.assertEqual(stats["edges"], 1)
        self.assertEqual(stats["isolates"], 1)
        self.assertEqual({node.attrib["id"] for node in nodes}, {"paper:W1", "paper:W2", "paper:W3"})
        self.assertEqual(edges[0].attrib["source"], "paper:W1")
        self.assertEqual(edges[0].attrib["target"], "paper:W2")
        self.assertEqual(first_values["authors"], "Ada Author, Ben Researcher")
        self.assertEqual(first_values["hover_label"], "year unavailable | 100 citations | One")
        self.assertEqual(first_values["layout_anchor"], "false")
        self.assertEqual(first_values["component_size"], "2")
        self.assertEqual(first_values["component_role"], "small_component")
        self.assertEqual(first_color.attrib["a"], "0.72")
        self.assertEqual(isolate_values["layout_anchor"], "true")
        self.assertEqual(isolate_values["component_size"], "1")
        self.assertEqual(isolate_values["component_role"], "isolate")
        self.assertEqual(isolate_color.attrib["a"], "0.58")
        self.assertGreaterEqual(float(isolate_size.attrib["value"]), 10.0)
        self.assertGreater(
            float(isolate_size.attrib["value"]),
            float(first_size.attrib["value"]),
        )
        self.assertIn("global citation count", stats["node_size"])
        self.assertEqual(stats["node_size_range"], [10.0, 26.0])

    def test_paper_categories_aggregate_papers_and_raw_citations(self):
        papers = [
            {
                "openalex_id": "W1",
                "domain": "Health Sciences",
                "field": "Medicine",
                "subfield": "Oncology",
                "cited_by_count": 100,
            },
            {
                "openalex_id": "W2",
                "domain": "Health Sciences",
                "field": "Medicine",
                "subfield": "Oncology",
                "cited_by_count": 40,
            },
            {
                "openalex_id": "W3",
                "domain": "Physical Sciences",
                "field": "Engineering",
                "subfield": "Electrical Engineering",
                "cited_by_count": 60,
            },
        ]
        citation_edges = [
            paper_citation_edge("W1", "W2"),
            paper_citation_edge("W2", "W3"),
        ]

        nodes, edges = paper_category_graph_rows(
            papers,
            citation_edges,
            "domain",
            school="harvard",
        )

        by_label = {row["label"]: row for row in nodes}
        self.assertEqual(by_label["Health Sciences"]["paper_count"], 2)
        self.assertEqual(by_label["Health Sciences"]["global_citations"], 140)
        self.assertEqual(by_label["Physical Sciences"]["paper_count"], 1)
        self.assertEqual(sum(row["raw_citation_count"] for row in edges), 2)
        health_id = by_label["Health Sciences"]["id"]
        physical_id = by_label["Physical Sciences"]["id"]
        edge_counts = {
            (row["source"], row["target"]): row["raw_citation_count"]
            for row in edges
        }
        self.assertEqual(edge_counts[(health_id, health_id)], 1)
        self.assertEqual(edge_counts[(health_id, physical_id)], 1)

    def test_paper_category_node_size_uses_only_global_citations(self):
        nodes = [
            {
                "id": "paper_field:a",
                "label": "Field A",
                "node_type": "paper_field",
                "school": "harvard",
                "domain": "Health Sciences",
                "field": "Field A",
                "subfield": "Unknown",
                "paper_count": 4,
                "global_citations": 100,
                "network_citation_links": 1,
            },
            {
                "id": "paper_field:b",
                "label": "Field B",
                "node_type": "paper_field",
                "school": "harvard",
                "domain": "Health Sciences",
                "field": "Field B",
                "subfield": "Unknown",
                "paper_count": 8,
                "global_citations": 100,
                "network_citation_links": 99,
            },
            {
                "id": "paper_field:c",
                "label": "Field C",
                "node_type": "paper_field",
                "school": "harvard",
                "domain": "Physical Sciences",
                "field": "Field C",
                "subfield": "Unknown",
                "paper_count": 2,
                "global_citations": 400,
                "network_citation_links": 2,
            },
        ]
        edges = [
            {
                "source": "paper_field:a",
                "target": "paper_field:b",
                "edge_type": "paper_paper",
                "raw_citation_count": 5,
                "weight": 5,
                "source_dataset": "OpenAlex referenced_works",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "paper-fields.gexf"
            stats = write_paper_category_gexf(path, nodes, edges, "field")
            root = ET.parse(path).getroot()
            gexf_nodes = {
                element.attrib["id"]: element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "node"
            }

            def size(identifier):
                return float(
                    next(
                        child.attrib["value"]
                        for child in gexf_nodes[identifier]
                        if child.tag.rsplit("}", 1)[-1] == "size"
                    )
                )

            values = {
                value.attrib["for"]: value.attrib["value"]
                for child in gexf_nodes["paper_field:a"]
                if child.tag.rsplit("}", 1)[-1] == "attvalues"
                for value in child
            }
            gexf_edge = next(
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "edge"
            )
        self.assertEqual(size("paper_field:a"), size("paper_field:b"))
        self.assertGreater(size("paper_field:c"), size("paper_field:a"))
        self.assertEqual(
            values["hover_label"],
            "Field A | 4 papers | 100 citations | 1 network links",
        )
        self.assertEqual(stats["papers"], 14)
        self.assertEqual(stats["global_citations"], 600)
        self.assertIn("global citation count", stats["node_size"])
        self.assertLessEqual(float(gexf_edge.attrib["weight"]), 1.0)
        self.assertEqual(
            next(
                value.attrib["value"]
                for child in gexf_edge
                if child.tag.rsplit("}", 1)[-1] == "attvalues"
                for value in child
                if value.attrib["for"] == "raw_citation_count"
            ),
            "5",
        )

    def test_paper_citations_are_limited_to_the_sample(self):
        papers = [
            {"openalex_id": "W1"},
            {"openalex_id": "W2"},
        ]
        edges = build_paper_citation_edges(
            papers,
            {
                "W1": ["https://openalex.org/W2", "https://openalex.org/W9"],
                "W2": ["https://openalex.org/W1", "https://openalex.org/W1"],
            },
        )
        self.assertEqual(
            [(edge["source"], edge["target"]) for edge in edges],
            [("W1", "W2"), ("W2", "W1")],
        )
        self.assertTrue(all(edge["edge_type"] == "paper_paper" for edge in edges))

    def test_citation_only_patent_gexf_includes_hover_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "patents.gexf"
            patents = [
                {
                    "patent_id": "us1",
                    "cpc": ["G06F3/048"],
                    "primary_cpc_group": "G06F3/048",
                    "cpc_section": "G",
                    "target_paper_count": 4,
                },
                {
                    "patent_id": "us2",
                    "cpc": ["H04L9/00"],
                    "primary_cpc_group": "H04L9/00",
                    "cpc_section": "H",
                    "target_paper_count": 2,
                },
            ]
            write_citation_only_gexf(
                path,
                "patent",
                patents,
                [patent_citation_edge("us1", "us2")],
            )
            root = ET.parse(path).getroot()
            patent = next(
                element
                for element in root.iter()
                if element.tag.rsplit("}", 1)[-1] == "node"
                and element.attrib["id"] == "patent:us1"
            )
            values = {
                value.attrib["for"]: value.attrib["value"]
                for child in patent
                if child.tag.rsplit("}", 1)[-1] == "attvalues"
                for value in child
            }
        self.assertEqual(values["cpc_group"], "G06F3/048")
        self.assertEqual(values["cpc_section"], "G")
        self.assertEqual(values["target_paper_count"], "4")
        self.assertEqual(values["within_network_degree"], "1")
        self.assertEqual(
            values["hover_label"],
            "US1 | CPC G06F3/048 | 1 citation links",
        )

    def test_patent_citations_are_limited_to_the_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "patent_citations.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["patent_id", "citation_patent_id", "citation_category"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "patent_id": "US-100-B2",
                            "citation_patent_id": "US-200-A1",
                            "citation_category": "cited by applicant",
                        },
                        {
                            "patent_id": "US-100-B2",
                            "citation_patent_id": "US-999-A1",
                            "citation_category": "outside sample",
                        },
                    ]
                )
            edges, stats = scan_patent_citations(
                path,
                {"100": "us100b2", "200": "us200a1"},
            )
        self.assertEqual(stats, {"rows_scanned": 2, "rows_matched": 1})
        self.assertEqual(edges[0]["source"], "us100b2")
        self.assertEqual(edges[0]["target"], "us200a1")
        self.assertEqual(edges[0]["edge_type"], "patent_patent")

    def test_patent_citations_stream_directly_from_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "g_us_patent_citation.tsv.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as package:
                package.writestr(
                    "g_us_patent_citation.tsv",
                    (
                        "patent_id\tcitation_patent_id\tcitation_category\n"
                        "100\t200\tcited by applicant\n"
                        "100\t999\toutside sample\n"
                    ),
                )
            edges, stats = scan_patent_citations(
                path,
                {"100": "us100", "200": "us200"},
            )
        self.assertEqual(stats, {"rows_scanned": 2, "rows_matched": 1})
        self.assertEqual(
            (edges[0]["source"], edges[0]["target"]),
            ("us100", "us200"),
        )

    def test_patentsview_uses_after_cursor_for_large_result_sets(self):
        client = PatentsViewClient("test-key")
        first_page = [
            {
                "patent_id": "100",
                "citation_patent_id": "999",
                "citation_sequence": index,
            }
            for index in range(1000)
        ]
        first_page[0]["citation_patent_id"] = "200"
        second_page = [
            {
                "patent_id": "200",
                "citation_patent_id": "100",
                "citation_sequence": 0,
            }
        ]
        with patch.object(
            client,
            "get",
            side_effect=[
                {"us_patent_citations": first_page, "total_hits": 1001},
                {"us_patent_citations": second_page, "total_hits": 1001},
            ],
        ) as get, patch("network.university_patent_dataset.time.sleep"):
            edges = client.induced_citations(
                {"100": "us100", "200": "us200"},
                batch_size=40,
            )
        second_options = get.call_args_list[1].args[0]["o"]
        self.assertEqual(second_options["after"], ["100", 999])
        self.assertEqual(
            {(edge["source"], edge["target"]) for edge in edges},
            {("us100", "us200"), ("us200", "us100")},
        )

    def test_overview_contains_all_three_citation_relations(self):
        papers = [
            {"openalex_id": "W1", "topic_id": "T1", "topic": "Medicine topic"},
            {"openalex_id": "W2", "topic_id": "T2", "topic": "Computing topic"},
        ]
        patents = [
            {"patent_id": "us1", "cpc": '["A61P35/00"]'},
            {"patent_id": "us2", "cpc": '["G06F3/01"]'},
        ]
        nodes, edges, stats = overview_rows(
            papers,
            patents,
            [{"source": "us1", "target": "W1"}],
            school="harvard",
            min_edge_count=1,
            paper_citations=[
                {
                    "source": "W2",
                    "target": "W1",
                    "edge_type": "paper_paper",
                }
            ],
            patent_citations=[
                {
                    "source": "us2",
                    "target": "us1",
                    "edge_type": "patent_patent",
                }
            ],
        )
        self.assertEqual(
            {edge["edge_type"] for edge in edges},
            {"paper_paper", "patent_paper", "patent_patent"},
        )
        self.assertTrue(
            any(
                edge["source"].startswith("science:")
                and edge["target"].startswith("science:")
                for edge in edges
            )
        )
        self.assertTrue(
            any(
                edge["source"].startswith("technology:")
                and edge["target"].startswith("technology:")
                for edge in edges
            )
        )
        self.assertEqual(
            stats["classified_raw_edges_by_type"],
            {"patent_paper": 1, "paper_paper": 1, "patent_patent": 1},
        )
        self.assertEqual({node["node_type"] for node in nodes}, {"science_topic", "cpc_group"})

    def test_raw_gexf_uses_two_columns_and_three_edge_styles(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "multiplex.gexf"
            papers = [
                {"openalex_id": "W1", "title": "One", "school": "harvard"},
                {"openalex_id": "W2", "title": "Two", "school": "harvard"},
            ]
            write_gexf(
                path,
                papers,
                [{"source": "us1", "target": "W1"}],
                paper_citations=[
                    {
                        "source": "W2",
                        "target": "W1",
                        "source_type": "paper",
                        "target_type": "paper",
                        "edge_type": "paper_paper",
                        "weight": 1.0,
                    }
                ],
                patent_citations=[
                    {
                        "source": "us2",
                        "target": "us1",
                        "source_type": "patent",
                        "target_type": "patent",
                        "edge_type": "patent_patent",
                        "weight": 1.0,
                    }
                ],
            )
            root = ET.parse(path).getroot()
        node_positions = {}
        edge_types = set()
        edge_colors = set()
        edge_alphas = set()
        edge_thickness_by_type = {}
        for element in root.iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "node":
                position = next(
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] == "position"
                )
                node_positions[element.attrib["id"]] = float(position.attrib["x"])
            elif tag == "edge":
                values = {
                    value.attrib["for"]: value.attrib["value"]
                    for value in element.iter()
                    if value.tag.rsplit("}", 1)[-1] == "attvalue"
                }
                edge_types.add(values["edge_type"])
                color = next(
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] == "color"
                )
                edge_colors.add((color.attrib["r"], color.attrib["g"], color.attrib["b"]))
                edge_alphas.add(float(color.attrib["a"]))
                thickness = next(
                    child
                    for child in element
                    if child.tag.rsplit("}", 1)[-1] == "thickness"
                )
                edge_thickness_by_type[values["edge_type"]] = float(
                    thickness.attrib["value"]
                )
        self.assertEqual(edge_types, {"paper_paper", "patent_paper", "patent_patent"})
        self.assertEqual(len(edge_colors), 3)
        self.assertEqual(edge_alphas, set(EDGE_RELATION_OPACITY.values()))
        self.assertEqual(edge_thickness_by_type["patent_paper"], 1.2)
        self.assertEqual(edge_thickness_by_type["paper_paper"], 0.85)
        self.assertEqual(edge_thickness_by_type["patent_patent"], 0.55)
        paper_x = {
            x for node, x in node_positions.items() if node.startswith("paper:")
        }
        patent_x = {
            x for node, x in node_positions.items() if node.startswith("patent:")
        }
        self.assertTrue(all(-1100.0 <= x <= -300.0 for x in paper_x))
        self.assertTrue(all(300.0 <= x <= 1100.0 for x in patent_x))
        self.assertGreater(len(paper_x), 1)
        self.assertGreater(len(patent_x), 1)

    def test_output_validation_counts_multiplex_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            school_root = Path(temporary) / "harvard"
            papers = [
                {"openalex_id": "W1", "title": "One", "school": "harvard"},
                {"openalex_id": "W2", "title": "Two", "school": "harvard"},
            ]
            patents = [
                {
                    "patent_id": "us1",
                    "patent_number": "1",
                    "cpc": [],
                    "target_paper_count": 1,
                },
                {
                    "patent_id": "us2",
                    "patent_number": "2",
                    "cpc": [],
                    "target_paper_count": 0,
                },
            ]
            cross_edges = [
                {"source": "us1", "target": "W1", "patent_number": "1"}
            ]
            paper_edges = [paper_citation_edge("W2", "W1")]
            patent_edges = [patent_citation_edge("us2", "us1")]
            write_csv(
                school_root / "sample-papers.csv",
                papers,
                ["openalex_id", "title", "school"],
            )
            write_csv(
                school_root / "sample-patents.csv",
                patents,
                ["patent_id", "patent_number", "cpc", "target_paper_count"],
            )
            write_csv(
                school_root / "sample-edges.csv",
                cross_edges,
                ["source", "target", "patent_number"],
            )
            all_edges = [
                {
                    "source": "us1",
                    "target": "W1",
                    "source_type": "patent",
                    "target_type": "paper",
                    "edge_type": "patent_paper",
                    "weight": 1.0,
                    "source_dataset": "Reliance on Science",
                },
                *paper_edges,
                *patent_edges,
            ]
            write_csv(
                school_root / "sample-all-edges.csv",
                all_edges,
                MULTIPLEX_EDGE_COLUMNS,
            )
            write_gexf(
                school_root / "harvard-paper-patent-sample.gexf",
                papers,
                cross_edges,
                paper_citations=paper_edges,
                patent_citations=patent_edges,
            )
            result = output_validation(school_root)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["layout"]["status"], "valid")
        self.assertGreater(result["layout"]["inter_partition_gap"], 0)
        self.assertEqual(
            result["edges_by_type"],
            {"patent_paper": 1, "paper_paper": 1, "patent_patent": 1},
        )


if __name__ == "__main__":
    unittest.main()
