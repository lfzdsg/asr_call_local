import os
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from voice_core import credentials, quickstart


class APIPresetTest(unittest.TestCase):
    def test_custom_endpoint_is_used_and_credential_is_scoped(self):
        endpoint = "https://api.example.test/v1"
        settings = quickstart.Settings(llm="custom", api_url=endpoint, api_model="test-model", agent=True, agent_mode="delegated")
        args = quickstart.voice_args(settings)
        self.assertEqual(args[args.index("--llm-url") + 1], endpoint)
        self.assertEqual(args[args.index("--model") + 1], "test-model")
        with patch.dict(os.environ, {}, clear=True), patch.object(credentials, "read_key") as read:
            read.side_effect = lambda t: {
                quickstart._target("deepseek"): "backend",
                quickstart._target(endpoint): "custom-key",
            }.get(t)
            quickstart.prepare_api(settings)
            self.assertEqual(os.environ["VOICE_LLM_API_KEY"], "custom-key")
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "backend")
            self.assertNotIn("VOICE_LLM_API_KEY", quickstart.opencode_env(settings, "dummy"))
            with self.assertRaisesRegex(ValueError, "还没设置"):
                quickstart.prepare_api(quickstart.Settings(
                    llm="custom", api_url="https://other.example.test/v1", api_model="test-model"))
        with self.assertRaises(ValueError):
            quickstart.Settings(llm="custom", api_url="http://remote.example.test/v1")

    @unittest.skipUnless(sys.platform == "win32", "Windows-only credential store")
    def test_windows_credential_roundtrip_with_dummy_key(self):
        name = "asr_local/test-" + uuid4().hex
        try:
            self.assertIsNone(credentials.read_key(name))
            credentials.write_key(name, "dummy-test-not-an-actual-key")
            self.assertEqual(credentials.read_key(name), "dummy-test-not-an-actual-key")
        finally:
            credentials.delete_key(name)
        self.assertIsNone(credentials.read_key(name))
