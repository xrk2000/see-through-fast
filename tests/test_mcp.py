"""CPU-only tests for the real standard-library MCP adapter."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from seethrough import mcp
from seethrough.config import SUBMIT_PARAMETER_SCHEMA


class MCPTests(unittest.TestCase):
    def test_shared_schema_is_complete_and_not_aliased(self):
        schema = mcp.TOOLS['submit'][2]
        self.assertEqual(schema['required'], ['images'])
        for name, field in SUBMIT_PARAMETER_SCHEMA.items():
            self.assertEqual(schema['properties'][name], field)
            self.assertIsNot(schema['properties'][name], field)
        self.assertIn('attention', schema['properties'])
        self.assertIn('resolution_depth', schema['properties'])

    def test_project_root_and_legacy_exports(self):
        import mcp_server
        self.assertEqual(mcp.PROJECT_ROOT, Path(__file__).resolve().parents[1])
        self.assertTrue(mcp.PROJECT_ROOT.is_absolute())
        self.assertIs(mcp_server.main, mcp.main)
        self.assertIs(mcp_server.tool_submit, mcp.tool_submit)
        self.assertIs(mcp_server.TOOLS, mcp.TOOLS)
        self.assertNotIn('TOOLS', vars(mcp_server))
        self.assertNotIn('BASE', vars(mcp_server))

    def test_multipart_preserves_zeros_false_and_shared_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'test.png'
            image.write_bytes(b'image bytes')
            calls = []
            def urlopen(request, timeout):
                calls.append((request, timeout))
                return io.BytesIO(b'{"id":"job-1"}')
            with patch.object(mcp.urllib.request, 'urlopen', side_effect=urlopen), patch.object(mcp, '_http') as recommend:
                result = mcp.tool_submit({'images': [str(image)], 'nf4': False, 'seed': 0,
                                          'activation_chunk_size': 0, 'vram_limit_gb': 0,
                                          'export_size': 0, 'resolution_depth': 768,
                                          'attention': 'auto', 'vram_trace': False,
                                          'no_stage_offload': False, 'ignored_unknown': 9})
            recommend.assert_not_called()
            self.assertEqual(result['job_id'], 'job-1')
            body = calls[0][0].data.decode('utf-8')
            for name in ('nf4', 'seed', 'activation_chunk_size', 'vram_limit_gb', 'export_size', 'vram_trace', 'no_stage_offload'):
                self.assertIn(f'name="{name}"\r\n\r\n0\r\n', body)
            self.assertIn('name="resolution_depth"\r\n\r\n768\r\n', body)
            self.assertIn('filename="test.png"', body)
            self.assertNotIn('ignored_unknown', body)
            self.assertEqual(calls[0][1], 120)

    def test_defaults_recommend_and_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'a.png'; image.write_bytes(b'x')
            with patch.object(mcp, '_http', return_value={'nf4': True, 'resolution': 1280, 'export_size': 2048}) as http:
                with patch.object(mcp.urllib.request, 'urlopen', return_value=io.BytesIO(b'{"id":"j"}')) as opener:
                    mcp.tool_submit({'images': [str(image)]})
            http.assert_called_once_with('GET', '/api/recommend', timeout=15)
            body = opener.call_args.args[0].data.decode()
            self.assertIn('name="nf4"\r\n\r\n1\r\n', body)
            self.assertIn('name="resolution"\r\n\r\n1280\r\n', body)
            self.assertIn('name="activation_chunk_size"\r\n\r\n1024\r\n', body)

    def test_invalid_input_fails_before_network(self):
        with patch.object(mcp, '_http') as http, patch.object(mcp.urllib.request, 'urlopen') as opener:
            with self.assertRaises(ValueError):
                mcp.tool_submit({'images': []})
            with self.assertRaises(FileNotFoundError):
                mcp.tool_submit({'images': ['missing_input_for_mcp_test.png']})
            http.assert_not_called(); opener.assert_not_called()

    def test_protocol_control_messages_do_not_start_webui(self):
        sent = []
        with patch.object(mcp, '_send', side_effect=sent.append), patch.object(mcp, '_ensure_webui') as ensure:
            mcp.handle({'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18'}})
            mcp.handle({'id': 2, 'method': 'tools/list'})
            mcp.handle({'id': 3, 'method': 'ping'})
            mcp.handle({'method': 'notifications/initialized'})
            ensure.assert_not_called()
        self.assertEqual([message['id'] for message in sent], [1, 2, 3])
        self.assertEqual(sent[0]['result']['protocolVersion'], '2025-06-18')
        self.assertEqual(len(sent[1]['result']['tools']), len(mcp.TOOLS))

    def test_tool_call_errors_are_protocol_messages(self):
        sent = []
        with patch.object(mcp, '_send', side_effect=sent.append), patch.object(mcp, '_ensure_webui', side_effect=RuntimeError('offline')):
            mcp.handle({'id': 1, 'method': 'tools/call', 'params': {'name': 'recommend'}})
            mcp.handle({'id': 2, 'method': 'tools/call', 'params': {'name': 'missing'}})
        self.assertTrue(sent[0]['result']['isError'])
        self.assertIn('offline', sent[0]['result']['content'][0]['text'])
        self.assertEqual(sent[1]['error']['code'], -32602)

    def test_status_retains_memory_and_full_results(self):
        job = {'id': 'j', 'status': 'done', 'memory': {'peak_allocated_bytes': 123},
               'results': [{'name': 'a', 'psd': '/runs/j/out/a.psd'}]}
        with patch.object(mcp, '_get_job', return_value=job):
            result = mcp.tool_status({'job_id': 'j'})
        self.assertEqual(result['memory'], job['memory'])
        self.assertEqual(result['results'], job['results'])

    def test_ensure_webui_uses_absolute_root_launcher_without_real_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            with patch.object(mcp, 'PROJECT_ROOT', project), patch.object(mcp, 'APP_DIR', str(project)), patch.object(mcp, 'AUTOSTART', True):
                with patch.object(mcp, '_http', side_effect=[ConnectionError('offline'), {}]), patch('subprocess.Popen') as spawn:
                    mcp._ensure_webui()
            self.assertEqual(spawn.call_args.args[0][1], str(project / 'webui.py'))
            self.assertTrue(Path(spawn.call_args.args[0][1]).is_absolute())
            self.assertEqual(spawn.call_args.kwargs['cwd'], str(project))

    def test_autostart_disabled_does_not_spawn(self):
        with patch.object(mcp, 'AUTOSTART', False), patch.object(mcp, '_http', side_effect=ConnectionError('offline')), patch('subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, 'WebUI'):
                mcp._ensure_webui()
            spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
