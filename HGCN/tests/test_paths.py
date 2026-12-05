"""Check relocation compatibility without weakening data or configuration checks."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import _paths


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RelocationChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.addCleanup(patch.stopall)
        patch.object(_paths, 'ROOT', self.root).start()
        self.old = 'HGCN/example.py'
        self.new = 'HGCN/scripts/example.py'
        self.archive = 'HGCN/results/source_archives/original/HGCN/example.py'
        for name, content in [(self.new, b'new path'), (self.archive, b'original path'),
                              (_paths.HELPER, b'path support'), ('data.bin', b'frozen data')]:
            p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
        self.entry=dict(new_path=self.new, archive_path=self.archive,
                        old_sha256=sha(self.root/self.archive),new_sha256=sha(self.root/self.new))
        registry=dict(schema=1,entries={self.old:self.entry},
                      support_sha256={_paths.HELPER:sha(self.root/_paths.HELPER)})
        p=self.root/_paths.REGISTRY;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(registry))

    def test_exact_archived_source_resolves_after_approved_move(self):
        resolved=_paths.recorded_path(self.old,self.entry['old_sha256'])
        self.assertEqual(resolved,self.root/self.archive)
        self.assertEqual(_paths.recorded_path('data.bin',sha(self.root/'data.bin')),self.root/'data.bin')

    def test_further_source_edits_are_rejected(self):
        (self.root/self.new).write_text('unexpected model edit')
        with self.assertRaises(ValueError):_paths.recorded_path(self.old,self.entry['old_sha256'])

    def test_archive_damage_is_rejected(self):
        (self.root/self.archive).write_text('damaged original')
        with self.assertRaises(ValueError):_paths.recorded_path(self.old,self.entry['old_sha256'])

    def test_data_change_has_no_source_archive_fallback(self):
        expected=sha(self.root/'data.bin');(self.root/'data.bin').write_bytes(b'changed data')
        with self.assertRaises(ValueError):_paths.recorded_path('data.bin',expected)

    def test_legacy_manifest_accepts_only_paths_not_settings(self):
        data=sha(self.root/'data.bin')
        old=dict(settings={'lr':.05,'base_config':self.old},source_sha256={self.old:self.entry['old_sha256'],'data.bin':data})
        current=dict(settings={'lr':.05,'base_config':self.new},source_sha256={self.new:self.entry['new_sha256'],
            self.archive:self.entry['old_sha256'],'data.bin':data,
            _paths.HELPER:sha(self.root/_paths.HELPER),_paths.REGISTRY:sha(self.root/_paths.REGISTRY)})
        self.assertTrue(_paths.path_only_manifest_match(old,current))
        current['settings']={'lr':.1,'base_config':self.new}
        self.assertFalse(_paths.path_only_manifest_match(old,current))

    def test_intermediate_source_version_remains_verifiable(self):
        middle=self.root/'HGCN/results/source_archives/intermediate/example.py'
        middle.parent.mkdir(parents=True,exist_ok=True)
        middle.write_bytes(b'intermediate path edit')
        registry_path=self.root/_paths.REGISTRY
        registry=json.loads(registry_path.read_text())
        registry['history']=[dict(old_path=self.new,new_path=self.new,
            old_sha256=sha(middle),new_sha256=self.entry['new_sha256'],
            archive_path=str(middle.relative_to(self.root)))]
        registry_path.write_text(json.dumps(registry))
        self.assertEqual(_paths.recorded_path(self.new,sha(middle)),middle)

    def test_unregistered_source_change_is_rejected(self):
        old=dict(source_sha256={'other.py':'original'})
        current=dict(source_sha256={'other.py':'changed'})
        self.assertFalse(_paths.path_only_manifest_match(old,current))


if __name__=='__main__':
    unittest.main()
