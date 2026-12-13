"""Stdlib tests for fetch_model.py:  python3 -m unittest test_fetch_model  (from scripts/adaint)."""

import io
import os
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path

import fetch_model as fm


class Evil:
    def __reduce__(self):
        return (os.system, ("echo should-never-run",))


def checkpoint(payload) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(payload, protocol=2))
        z.writestr("archive/version", "3\n")
    return buf.getvalue()


class FetchModelTests(unittest.TestCase):
    def test_a_pickle_that_names_anything_else_is_refused(self):
        with self.assertRaises(pickle.UnpicklingError) as cm:
            fm.read_checkpoint(checkpoint({"state_dict": Evil()}))
        self.assertIn("refusing posix.system", str(cm.exception).replace("nt.system", "posix.system"))

    def test_a_checkpoint_with_the_wrong_hash_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "x.pth", Path(d) / "m.bin"
            src.write_bytes(checkpoint({"state_dict": {}}))
            self.assertEqual(fm.main(["--from", str(src), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

    def test_strided_tensors_are_gathered_in_c_order(self):
        from array import array
        storage = array("f", [0, 1, 2, 3, 4, 5])
        t = fm._rebuild_tensor(storage, 0, (2, 3), (1, 2))  # a transposed 3x2
        self.assertEqual(list(t.data), [0, 2, 4, 1, 3, 5])
        self.assertEqual(t.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
