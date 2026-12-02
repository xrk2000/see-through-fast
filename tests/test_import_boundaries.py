"""Import boundaries run in fresh -S interpreters, not pytest's shared torch state."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ('torch', 'numpy', 'flask', 'diffusers', 'transformers', 'bitsandbytes', 'sageattention', 'PIL', 'cv2')


def fresh_python(arguments, input_text=None):
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return subprocess.run([sys.executable, '-B', '-S', *arguments], cwd=ROOT,
                          input=input_text, capture_output=True, text=True,
                          encoding='utf-8', errors='replace', timeout=30, env=env)


class ImportBoundaryTests(unittest.TestCase):
    def test_application_imports_without_gpu_web_dependencies_or_side_effects(self):
        code = f'''
import importlib, pathlib, subprocess, sys, urllib.request
sys.path.insert(0, {str(ROOT)!r})
def forbidden(*args, **kwargs):
    raise AssertionError('Import attempted I/O or process startup')
urllib.request.urlopen = forbidden
subprocess.Popen = forbidden
pathlib.Path.mkdir = forbidden
modules = (
    'seethrough', 'seethrough.config', 'seethrough.events', 'seethrough.model_store',
    'seethrough.engine', 'seethrough.mcp', 'tools.benchmark_memory', 'tools.sage_ab',
    'mcp_server', 'sage_ab',
)
for name in modules:
    importlib.import_module(name)
loaded = sorted(name for name in {FORBIDDEN!r} if name in sys.modules)
assert not loaded, loaded
print('imports-ok')
'''
        result = fresh_python(['-c', code])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'imports-ok')

    def test_activation_kernel_defaults_before_gpu_import(self):
        code = '''
import os, sys
for key in ('USE_HUB_KERNELS', 'DISABLE_KERNEL_MAPPING'):
    os.environ.pop(key, None)
if sys.argv[1] == 'explicit':
    os.environ.update(USE_HUB_KERNELS='1', DISABLE_KERNEL_MAPPING='0')
import seethrough.engine
flags = (os.environ['USE_HUB_KERNELS'], os.environ['DISABLE_KERNEL_MAPPING'])
assert flags == (('1', '0') if sys.argv[1] == 'explicit' else ('0', '1')), flags
assert not {'transformers', 'diffusers', 'kernels'} & sys.modules.keys()
'''
        for mode in ('default', 'explicit'):
            with self.subTest(mode=mode):
                result = fresh_python(['-c', code, mode])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_tool_help_does_not_need_torch_or_sageattention(self):
        for script in ('tools/benchmark_memory.py', 'tools/sage_ab.py', 'sage_ab.py'):
            with self.subTest(script=script):
                result = fresh_python([script, '--help'])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout.lower())
                self.assertNotIn('Traceback', result.stderr)

    def test_sage_rejects_zero_resolution_before_importing_gpu_dependencies(self):
        result = fresh_python(['tools/sage_ab.py', '--resolution', '0', '--img', 'not-needed.png'])
        self.assertEqual(result.returncode, 2)
        self.assertIn('resolution, steps and repeat must be positive', result.stderr)
        self.assertNotIn('ModuleNotFoundError', result.stderr)

    def test_mcp_stdio_control_protocol_with_no_site_packages(self):
        messages = [
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18'}},
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
            {'jsonrpc': '2.0', 'id': 3, 'method': 'ping'},
        ]
        result = fresh_python(['mcp_server.py'], ''.join(json.dumps(message) + '\n' for message in messages))
        self.assertEqual(result.returncode, 0, result.stderr)
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([response['id'] for response in responses], [1, 2, 3])
        self.assertEqual(responses[0]['result']['protocolVersion'], '2025-06-18')
        tools = {tool['name']: tool for tool in responses[1]['result']['tools']}
        self.assertIn('vram_limit_gb', tools['submit']['inputSchema']['properties'])
        self.assertIn('activation_chunk_size', tools['submit']['inputSchema']['properties'])
        self.assertNotIn('自动拉起', result.stderr)


class FakeEngine:
    def __init__(self, fail_first=False, incomplete=False):
        self.calls = []
        self.closed_generators = []
        self.resets = 0
        self.closed = False
        self.last_memory = None
        self.fail_first = fail_first
        self.incomplete = incomplete

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.closed = True

    def reset(self):
        self.resets += 1

    def run_single_staged(self, srcp, output, **params):
        self.calls.append((srcp, output, params))
        index = len(self.calls)
        try:
            yield 'stage1-start', None
            self.last_memory = {'peak_allocated_bytes': 100 + index, 'peak_reserved_bytes': 200 + index}
            if self.fail_first and index == 1:
                raise RuntimeError('simulated recoverable failure')
            if not self.incomplete:
                yield 'stage3', {'parts': 2, 'psd': None, 'memory': self.last_memory}
        finally:
            self.closed_generators.append(index)


class BenchmarkToolTests(unittest.TestCase):
    def test_serial_multi_image_multi_resolution_uses_one_engine_and_keeps_zero(self):
        from tools import benchmark_memory as tool
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / 'first.png'; first.write_bytes(b'x')
            second = root / 'second.png'; second.write_bytes(b'y')
            out = root / 'results'
            args = tool.build_parser().parse_args(['--srcp', str(first), str(second), '--output', str(out),
                                                   '--resolution', '1536', '1792', '--budget', '0',
                                                   '--seed', '0', '--activation-chunk-size', '0', '--no-save-psd'])
            engine = FakeEngine()
            with redirect_stdout(io.StringIO()):
                status = tool.run_benchmark(args, engine_factory=lambda: engine)
            self.assertEqual(status, 0)
            self.assertEqual([call[2]['resolution'] for call in engine.calls], [1536, 1792, 1536, 1792])
            self.assertEqual([Path(call[0]).name for call in engine.calls], ['first.png', 'first.png', 'second.png', 'second.png'])
            self.assertTrue(all(call[2]['vram_limit_gb'] == 0 and call[2]['seed'] == 0 and call[2]['activation_chunk_size'] == 0 for call in engine.calls))
            self.assertTrue(engine.closed)
            self.assertEqual(engine.closed_generators, [1, 2, 3, 4])
            report = json.loads((out / 'benchmark.json').read_text(encoding='utf-8'))
            self.assertEqual(len(report['cases']), 4)
            self.assertEqual(report['cases'][-1]['peak_allocated_bytes'], 104)

    def test_failure_is_saved_and_next_case_can_use_reset_engine(self):
        from tools import benchmark_memory as tool
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); image = root / 'a.png'; image.write_bytes(b'x')
            out = root / 'out'
            args = tool.build_parser().parse_args(['--srcp', str(image), '--output', str(out), '--repeat', '2', '--continue-on-error'])
            engine = FakeEngine(fail_first=True)
            with redirect_stdout(io.StringIO()):
                status = tool.run_benchmark(args, engine_factory=lambda: engine)
            self.assertEqual(status, 1)
            self.assertEqual(engine.resets, 1)
            self.assertEqual(engine.closed_generators, [1, 2])
            self.assertTrue(engine.closed)
            cases = json.loads((out / 'benchmark.json').read_text(encoding='utf-8'))['cases']
            self.assertFalse(cases[0]['ok']); self.assertTrue(cases[1]['ok'])
            self.assertIn('simulated recoverable failure', cases[0]['error'])
            self.assertEqual(cases[0]['peak_allocated_bytes'], 101)

    def test_missing_completion_is_not_reported_as_success(self):
        from tools import benchmark_memory as tool
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); image = root / 'a.png'; image.write_bytes(b'x')
            args = tool.build_parser().parse_args(['--srcp', str(image), '--output', str(root / 'out')])
            engine = FakeEngine(incomplete=True)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(tool.run_benchmark(args, engine_factory=lambda: engine), 1)
            self.assertTrue(engine.closed)
            self.assertEqual(engine.resets, 1)


if __name__ == '__main__':
    unittest.main()
