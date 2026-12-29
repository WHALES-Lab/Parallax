"""Gephi setup should be repeatable and keep user-edited graphs intact."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

from scripts.bootstrap import BootstrapInstaller, included_gephi_datasets
from scripts.prepare_datasets import prepare_datasets


class DatasetSetupTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.directory = self.root / "datasets" / "gephi"
        self.directory.mkdir(parents=True)
        self.archive = self.directory / "university_patent.zip"
        self.graphs = included_gephi_datasets(self.root)
        with ZipFile(self.archive, "w") as bundle:
            for graph in self.graphs:
                bundle.writestr(graph.relative_to(self.directory).as_posix(), "<gexf/>")

    def test_gephi_setup_unpacks_once(self):
        installer = BootstrapInstaller(root=self.root, case="gephi")
        installer.setup_gephi_datasets()
        self.assertEqual(installer.results[-1].status, "ok")
        self.assertTrue(all(path.read_text() == "<gexf/>" for path in self.graphs))
        self.graphs[0].write_text("custom")
        installer.setup_gephi_datasets()
        self.assertEqual(self.graphs[0].read_text(), "custom")

    def test_verify_only_and_literature_do_not_unpack(self):
        for case, verify in (("literature", False), ("all", True)):
            installer = BootstrapInstaller(root=self.root, case=case, verify_only=verify)
            installer.setup_gephi_datasets()
            self.assertFalse((self.directory / "university_patent").exists())

    def test_invalid_archive_leaves_no_partial_installation(self):
        with ZipFile(self.archive, "a") as bundle:
            bundle.writestr("university_patent/../unexpected", "not a graph")
        with self.assertRaises(ValueError):
            prepare_datasets(self.directory)
        self.assertEqual(list(self.directory.iterdir()), [self.archive])
