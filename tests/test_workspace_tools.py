from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from voice_core.local_tasks import disk_request
from voice_core.mcp_web import handle
from voice_core.routing import route_candidate
from voice_core.tool_registry import permits_public_search, wants_public_search
from voice_core.workspace import candidate, resolve_workspace


class WorkspaceToolsTest(TestCase):
    def test_user_phrases_are_not_plain_chat(self):
        self.assertIsNotNone(disk_request("我的意思是看一下电脑的存储还有多少"))
        self.assertEqual(route_candidate("看看这个目录"),"direct")
        root = r"E:\projects\sample-voice"
        self.assertEqual(candidate(f"**{root}**"),root)
        self.assertEqual(candidate("file:///E:/projects/demo").replace("/", "\\"),r"E:\projects\demo")
        self.assertIsNone(candidate("https://example.invalid/path"))
        self.assertIsNone(candidate(r"\\host\share\a"))

    def test_local_mcp_does_not_need_a_model_for_discovery(self):
        response = handle({"id":1,"method":"tools/list"})
        self.assertEqual(response["result"]["tools"][0]["name"],"search")
        response = handle({"id":2,"method":"tools/call","params":{"name":"search","arguments":{"query":r"E:\not-public"}}})
        self.assertTrue(response["result"]["isError"])
        result = handle({"id":3,"method":"tools/call","params":{"name":"search","arguments":{"query":"DeepSeek docs"}}},
                        lambda q: [{"title":q,"url":"https://example.com"}])
        self.assertIn("DeepSeek docs", result["result"]["content"][0]["text"])

    def test_public_search_recognizes_conversational_requests_and_respects_opt_out(self):
        for question in ("帮我搜一下 Python 的官方文档", "你能帮我搜索一下 Python 发布说明吗？",
                         "让 OpenCode 搜一下 OpenAI 的官方公告", "帮我联网查一下官方公告"):
            self.assertTrue(wants_public_search(question), question)
        for question in ("不要联网搜索 Python 官方文档", "不用联网查 Python 官方文档", "别上网搜 Python 官方文档",
                         "联网查一下我微信上的消息", "帮我搜一下当前仓库的 README"):
            self.assertFalse(wants_public_search(question), question)

    def test_agent_public_search_permission_is_independent_of_subject(self):
        for question in ("看一下今天的A股形势呢。", "今天英超有比赛吗？", "这周会有流星雨吗？",
                         "Python 是什么？", "你好"):
            self.assertTrue(permits_public_search(question), question)
        for question in ("不要联网查今天A股走势", "查我个人账户今天的A股表现", "看看当前仓库", "看看我微信的消息"):
            self.assertFalse(permits_public_search(question), question)
        blocked = handle({"id": 4, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "我的证券账户"}}})
        self.assertTrue(blocked["result"]["isError"])
