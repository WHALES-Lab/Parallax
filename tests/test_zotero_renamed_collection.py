"""Reading identity and annotation recovery must survive collection renames."""
import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from tests.test_literature_sessions import review_fixture


class RenamedZoteroCollectionTests(unittest.TestCase):
    def setUp(self):
        self.previous_cwd = Path.cwd()
        self.temp = tempfile.TemporaryDirectory()
        os.chdir(self.temp.name)
        self.review = review_fixture()
        self.review['papers'][0]['zotero_item_id'] = 10
        self.annotation = {
            'source': 'zotero_pdf_reader', 'zotero_annotation_key': 'ANN-A',
            'zotero_annotation_item_id': 20, 'zotero_parent_item_id': 10,
            'zotero_parent_title': 'Interaction History', 'page': '4',
            'type': 'highlight', 'text': 'Interaction history supports recovery of interrupted tasks.',
        }
        self.paper = {
            'zotero_item_id': 10, 'zotero_key': 'KEY-A', 'title': 'Interaction History',
            'item_type': 'journalArticle', 'tags': ['cite'], 'notes': [],
            'collections': ['Renamed review'], 'attachments': [],
        }
        self.snapshot = {'ok': True, 'papers': [self.paper], 'collections': [
            {'collectionID': 12, 'collectionName': 'Renamed review'}]}
        self.episode = {
            'id': 'LE-rename', 'kind': 'zotero_reading', 'status': 'active',
            'phase': 'reading_ready', 'collection': 'Original review',
            'scope_paper_ids': ['P001'], 'started_at': cli.now(),
            'cursor': {'path': str(Path(self.temp.name) / 'events.jsonl'), 'offset': 0},
            'before_db': {'ok': True, 'papers': [{**self.paper, 'tags': []}], 'collections': [
                {'collectionID': 12, 'collectionName': 'Original review'}]},
            'before_pdf': {'ok': True, 'annotations': [self.annotation]},
        }
        self.review['papers'][0]['annotations'] = [copy.deepcopy(self.annotation)]
        self.review['episodes'] = [self.episode]

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.temp.cleanup()

    def read_by_identity(self, db_path='', collection='', **kwargs):
        self.assertEqual(collection, '')
        self.assertEqual(kwargs['item_ids'], [10])
        return copy.deepcopy(self.snapshot)

    def test_live_rename_preserves_annotations_and_reads_new_cite_tags(self):
        self.review['papers'][0]['status'] = 'read'
        with (patch('cli.read_live_events_since', return_value=[]),
              patch('cli.read_zotero_snapshot', side_effect=self.read_by_identity),
              patch('cli.read_zotero_pdf_annotations', return_value={'ok': True, 'annotations': [self.annotation]})):
            cli.sync_literature_zotero_episode({'literature_review_contexts': []}, self.review, self.episode)
        self.assertEqual(self.episode['collection'], 'Renamed review')
        self.assertEqual(self.episode['collection_id'], 12)
        self.assertEqual(len(self.review['papers'][0]['annotations']), 1)
        self.assertEqual(self.review['papers'][0]['status'], 'cite')

    def test_final_recovery_repairs_already_empty_cli_state_without_duplicates(self):
        self.review['papers'][0]['annotations'] = []
        self.review['papers'][0]['status'] = 'read'
        self.episode['before_db'] = {'ok': True, 'papers': [], 'collections': self.snapshot['collections']}
        self.episode['before_pdf'] = {'ok': True, 'annotations': []}
        with (patch('cli.read_zotero_snapshot', side_effect=self.read_by_identity),
              patch('cli.read_zotero_pdf_annotations', return_value={'ok': True, 'annotations': [self.annotation]})):
            recovered = cli.recover_zotero_collection_evidence(self.review, self.episode)
            repeated = cli.recover_zotero_collection_evidence(self.review, self.episode)
        self.assertTrue(recovered['ok'])
        self.assertTrue(repeated['ok'])
        self.assertEqual(self.episode['collection'], 'Renamed review')
        self.assertEqual(self.episode['collection_id'], 12)
        self.assertEqual(len(self.review['papers'][0]['annotations']), 1)
        self.assertEqual(self.review['papers'][0]['status'], 'cite')

    def test_import_uses_captured_collection_id_after_rename(self):
        self.episode['phase'] = 'importing'
        with patch('cli.read_zotero_snapshot', return_value=self.snapshot) as read:
            cli.read_zotero_episode_snapshot(self.review, self.episode)
        read.assert_called_once_with('', '12')
        self.assertEqual(self.episode['collection'], 'Renamed review')

    def test_unknown_scope_is_not_treated_as_annotation_deletion_or_successful_close(self):
        self.review['papers'][0].pop('zotero_item_id')
        self.review['papers'][0].pop('zotero_key')
        self.episode['before_db'] = {'ok': True, 'papers': [], 'collections': []}
        self.episode['scope_paper_ids'] = ['P001']
        with (patch('cli.read_live_events_since', return_value=[{'type': 'bridge_stopped'}]),
              patch('cli.read_zotero_snapshot', return_value={'ok': True, 'papers': [], 'collections': []}),
              patch('cli.read_zotero_pdf_annotations') as annotations):
            cli.sync_literature_zotero_episode({'literature_review_contexts': []}, self.review, self.episode)
        annotations.assert_not_called()
        self.assertEqual(len(self.review['papers'][0]['annotations']), 1)
        self.assertEqual(self.episode['status'], 'active')
        self.assertNotIn('final_evidence_synced_at', self.episode)


if __name__ == '__main__':
    unittest.main()
