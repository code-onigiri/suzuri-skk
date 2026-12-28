import struct
import unittest

import torch

from finetune_v11 import export_v11, load_v11


class V11RoundTripTest(unittest.TestCase):
    def test_warm_start_and_head_only_export(self):
        ctx, cand, dctx, dq, dsem, dsyn, dfuse = 2, 2, 2, 3, 2, 1, 2
        dcand = dsem + dsyn
        blob = struct.pack("<8s7I", b"SZSK0009", ctx, cand, dctx, dq, dsem, dsyn, dfuse)
        blob += struct.pack("<4b4f6b2f", -2, 4, 3, 1, 0.25, 0.5, 0.5, 1.0,
                            4, -2, 1, 5, -1, -3, 0.5, 0.25)
        n_dense = (8 + dq * (3 * dctx + 1) + dcand * (dq + 1)
                   + 2 * dsem * (dctx + 1) + 52 + dfuse * 54 + 1)
        blob += struct.pack(f"<{n_dense}f", *(i / 128 for i in range(n_dense)))
        model, offset = load_v11(blob)
        self.assertEqual(export_v11(model, blob, offset), blob)
        torch.testing.assert_close(model.ctx_emb.weight[0], torch.tensor([-0.5, 1.0]))
        torch.testing.assert_close(model.cand_emb.weight[1], torch.tensor([1.25, -0.25, -0.75]))
        torch.testing.assert_close(torch.nn.functional.softplus(model.ctx_sal_raw),
                                   torch.tensor([0.5, 1.0]))
        with torch.no_grad():
            model.f_fc2.weight.add_(1)
        adapted = export_v11(model, blob, offset)
        self.assertEqual(adapted[:-12], blob[:-12])
        self.assertNotEqual(adapted[-12:-4], blob[-12:-4])
        self.assertEqual(adapted[-4:], blob[-4:])


if __name__ == "__main__":
    unittest.main()
