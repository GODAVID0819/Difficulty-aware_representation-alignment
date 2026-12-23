"""Exercise both staging modes on temporary fixtures, without selecting a live job."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import unittest
from unittest.mock import patch
import ledger
from ledger import book


class Ledger(unittest.TestCase):
    def test_matching_and_resume(self):
        # Mirror only the paths used for computing the signature.
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"codebase"/"experiments"/"temp"
            root.mkdir(parents=True)
            for filename in ["ledger.py","weights.py","official_sit.py","run_release.py","environment.sh"]:
                shutil.copy2(ledger.ROOT/filename,root/filename)
            for rel in ["codebase/src/diffusion_alignment/models/sit.py","irepa/ldm/models/autoencoder.py"]:
                target=Path(tmp)/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ledger.ROOT.parents[2]/rel,target)
            cases={}
            with patch.object(ledger,"ROOT",root),patch.object(ledger,"PLAN",root/"plan.json"):
                for mode in ledger.MODES:
                    ledger.choose(mode)
                    c=ledger.config()
                    self.assertEqual(len(list(book.tasks(c))),192)
                    self.assertEqual(c["primary"],"base_snr")
                    cases[mode]=c
                    ledger.PLAN.unlink()
            self.assertNotEqual(cases["reuse-rae"]["sig"],cases["rerun-both"]["sig"])
            c=cases["reuse-rae"]
            j=next(book.tasks(c,["rae"]))
            with patch.object(book,"tasks",return_value=[j]):
                ledger.imported(c)
                self.assertEqual(book.read(ledger.reference(),j),book.read(c,j))
                book.path(c,j).with_suffix(".png").write_bytes(b"truncated")
                self.assertIsNone(book.read(c,j))
                ledger.imported(c)
                self.assertIsNotNone(book.read(c,j))
                self.assertIsNone(book.read(cases["rerun-both"],j))


if __name__=="__main__":
    unittest.main()

