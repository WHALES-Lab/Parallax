import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from literature.annotation_context import read_annotation_context, enrich_annotation_context
from literature.academic_synthesis import claim_plan_prompt, prose_prompt, semantic_plan_patch_prompt, semantic_evidence_audit_prompt
from tests.test_academic_synthesis import sample_review_and_selection
from literature.academic_synthesis import build_evidence_packet, deterministic_claim_plan


class AnnotationContextTests(unittest.TestCase):
    def test_matches_quote_instead_of_treating_printed_page_as_pdf_index(self):
        quote = 'Persistent histories help collaborators restore the context of interrupted analytical work.'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'paper.pdf'; path.write_bytes(b'%PDF-test')
            with patch('literature.annotation_context._pdf_pages', return_value=(
                'An unrelated first page.',
                'The study evaluates context restoration. '+quote+' The authors examine how this mechanism works.',
                'A different page with an unrelated research direction.',
            )):
                result = read_annotation_context(path, quote, '158')
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['pdf_page'], 2)
        self.assertEqual(result['annotation_page'], '158')
        self.assertIn('study evaluates', result['text'])
        self.assertNotIn('unrelated research direction', result['text'])

    def test_unmatched_and_ambiguous_quotes_never_supply_unverified_context(self):
        quote = 'Persistent histories help collaborators restore the context of interrupted analytical work.'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'paper.pdf'; path.write_bytes(b'%PDF-test')
            for pages, reason in [(['different text'], 'quote_not_located'), ([quote, quote], 'quote_location_ambiguous')]:
                with patch('literature.annotation_context._pdf_pages', return_value=pages):
                    result = read_annotation_context(path, quote, '2')
                self.assertEqual(result['reason'], reason)
                self.assertNotIn('text', result)
        self.assertEqual(read_annotation_context('/missing/paper.pdf', quote)['reason'], 'local_pdf_unavailable')

    def test_same_context_reaches_planner_writer_patch_and_semantic_audit(self):
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        context = {'status': 'available', 'text': 'Distinct mechanism explanation from the original page.',
                   'pdf_page': 7, 'annotation_page': '7', 'source_path': '/local/paper.pdf'}
        with patch('literature.annotation_context.read_annotation_context', return_value=context):
            counts = enrich_annotation_context(packet, review['papers'])
        self.assertEqual(counts, {'available': 1, 'unavailable': 0})
        self.assertEqual(packet['case_payload']['evidence'][0]['source_context'], context)
        plan = deterministic_claim_plan(packet)
        for prompt in [claim_plan_prompt(packet), prose_prompt(packet, plan),
                       semantic_plan_patch_prompt(packet, plan, ['C001 [claim_not_entailed]: narrow this claim.']),
                       semantic_evidence_audit_prompt(packet, plan)]:
            self.assertIn(context['text'], prompt)
        writer = prose_prompt(packet, plan)
        self.assertIn('same claim ID can support multiple', writer)
        self.assertIn('not a minimum or validation rule', writer)


if __name__ == '__main__':
    unittest.main()
