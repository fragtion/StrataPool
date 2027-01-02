"""StrataPool on a PS5 (docs/PS5.md): two server defaults made for other AMD cards stay off there, and only there."""
import unittest

from serve import qwen4_card_env
from strata_control import vram_fit


class Ps5Defaults(unittest.TestCase):
    ARGS = ["--native", "x.gguf", "--mtp", "d", "--max-context", "262144", "--kv", "int8", "--prefill", "4096"]

    def cfg(self, **env):
        return {"backend": "hip", "model_name": "qwen4-35b-a3b", "args": list(self.ARGS), "env": env}

    def test_driver_keeps_its_way_of_sharing_ram(self):
        def env(existing):
            return qwen4_card_env.safe_card_env({"backend": "hip"}, existing_env=existing, platform="linux",
                                                archs=["gfx1013"], streaming_experts=True)
        self.assertEqual(env({})["HSA_USERPTR_FOR_PAGED_MEM"], "0")
        self.assertNotIn("HSA_USERPTR_FOR_PAGED_MEM", env({"STRATA_PS5_STAGE_PCIE": "1"}))
        self.assertNotIn("HSA_SVM_FOR_PAGED_MEM", env({"STRATA_PS5_STAGE_PCIE": "1"}))

    def test_growing_context_gets_no_ram_window(self):
        grow = self.ARGS + ["--kv-grow"]
        args, parallel, _ = vram_fit.fit_start(self.cfg(STRATA_PS5_KV_GROW_RESIDENT="1"), list(grow), 7600, "hip")
        self.assertEqual((args, parallel), (grow, None))

    def test_other_configs_are_fitted_as_before(self):
        plain = vram_fit.fit_start(self.cfg(), list(self.ARGS), 8192, "hip")
        ps5_without_grow = vram_fit.fit_start(self.cfg(STRATA_PS5_KV_GROW_RESIDENT="1"), list(self.ARGS), 8192, "hip")
        self.assertEqual(plain, ps5_without_grow)


if __name__ == "__main__":
    unittest.main()
