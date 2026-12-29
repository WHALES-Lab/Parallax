"""Regression coverage for annotation-led, flexible Related Work generation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from literature.academic_synthesis import validate_prose, write_academic_synthesis
from core.local_llm import analyze_literature_organization_with_claude
from literature.literature_corpus import apply_literature_section_plan
from tests.test_academic_synthesis import sample_review_and_selection, add_second_direct_paper


class FlexibleStructureTests(unittest.TestCase):
    def test_organization_uses_late_annotations_and_retains_source_locators(self):
        excerpt = 'A complete annotation about collaborative work. ' * 15
        papers = [{
            'id': 'P001', 'title': 'Context in Collaboration',
            'annotations': [{'annotation_id': f'A{i}', 'page': str(i),
                             'quoted_text': excerpt + f'End of annotation {i}.'}
                            for i in range(1, 9)],
        }]
        payload = {'sections': [{
            'title': 'Maintaining Shared Context Across Interruptions in Human AI Collaborative Work',
            'focus': 'Connect the annotated mechanisms of retaining context.',
            'paper_ids': ['P001'],
        }], 'rationale': 'The annotations motivate continuity as the organizing argument.'}
        with patch('core.local_llm.claude_generate', return_value=(json.dumps(payload), 'test')) as generate:
            plan, _ = analyze_literature_organization_with_claude('Organize my annotations.', papers)
        self.assertEqual(len(plan['sections']), 1)
        prompt = generate.call_args.args[0]
        self.assertIn('no more than 4', prompt)
        self.assertIn('infer the organizing argument', prompt)
        records = json.loads(prompt.split('Available papers:\n', 1)[1])
        self.assertEqual(records[0]['annotations'][-1]['annotation_id'], 'A8')
        self.assertEqual(records[0]['annotations'][-1]['page'], '8')
        self.assertEqual(records[0]['annotations'][-1]['excerpt'], excerpt + 'End of annotation 8.')
        review, _ = sample_review_and_selection()
        with patch('literature.literature_corpus.write_review_state'), patch('literature.literature_corpus.append_review_event'):
            assignments = apply_literature_section_plan(review, plan['sections'], instruction='Organize my annotations.')
        self.assertEqual(len(assignments), 1)

    def test_four_sections_is_a_preference_and_explicit_six_are_preserved(self):
        payload = {'sections': [{'title': f'Supported Theme {i}', 'paper_ids': ['P001']}
                                for i in range(6)]}
        with patch('core.local_llm.claude_generate', return_value=(json.dumps(payload), 'test')):
            plan, _ = analyze_literature_organization_with_claude(
                'Use these six distinct sections.', [{'id': 'P001', 'title': 'Study'}])
        self.assertEqual(len(plan['sections']), 6)

    def test_writer_completes_without_forced_multi_paper_sentence_or_two_paragraphs(self):
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        plan = {'title': 'Continuity in Collaborative Work', 'sections': [{
            'title': 'Persistent Task Context', 'claims': [{
                'claim_id': 'C001', 'text': 'Interaction history helps users restore prior task context.',
                'readback_ids': ['RB001'], 'evidence_ids': ['E001'],
                'claim_type': 'synthesis', 'certainty': 'supported',
            }, {
                'claim_id': 'C002', 'text': 'Persistent context helps collaborators resume interrupted work.',
                'readback_ids': ['RB002'], 'evidence_ids': ['E002'],
                'claim_type': 'synthesis', 'certainty': 'supported',
            }],
        }]}
        prose = {'sections': [{'title': 'Persistent Task Context', 'paragraphs': [{
            'sentences': [{'claim_ids': [c['claim_id']], 'text': c['text']}
                          for c in plan['sections'][0]['claims']],
        }]}]}
        with tempfile.TemporaryDirectory() as folder, patch(
            'literature.academic_synthesis.run_claude_json', side_effect=[(plan, 'test writer'), (prose, 'test writer')]
        ) as generate:
            result = write_academic_synthesis(review, selection, Path(folder)/'related-work.md')
            self.assertTrue(result['prose_completed'], result['writer_errors'])
            self.assertEqual(result['output_kind'], 'academic_related_work')
            self.assertEqual(generate.call_count, 2)
            self.assertNotIn('Citation-ready Evidence Outline', result['output'].read_text())
        # Relaxing composition must not permit unknown evidence references.
        prose['sections'][0]['paragraphs'][0]['sentences'][0]['claim_ids'] = ['C999']
        self.assertFalse(validate_prose(prose, plan)['valid'])


if __name__ == '__main__':
    unittest.main()
