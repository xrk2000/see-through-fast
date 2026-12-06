# -*- coding: utf-8 -*-
'''See-through Fast MCP 服务器(纯标准库,stdio JSON-RPC,零第三方依赖)

工具全部转发给 WebUI HTTP API 执行(本进程不加载 CUDA,可与推理并行):
  recommend  按本机显存查询推荐配置
  submit     提交图片开始分层 PSD 推理(入队,串行执行)
  status     查询任务状态 / 进度 / 结果摘要
  wait       阻塞等待任务完成(轮询,带超时)
  export     拆图完成后按需导出 PSD(选目标画布与超分)
  jobs       列出最近任务
  artifacts  取任务产物的本地绝对路径与下载 URL

用法(MCP 客户端 stdio 接入):
  command = <python>, args = [<项目根>/mcp_server.py]

环境变量:
  SEETHROUGH_WEBUI          WebUI 基址,默认 http://127.0.0.1:8765
  SEETHROUGH_MCP_AUTOSTART  WebUI 不可达时自动拉起(默认 1;日志在 webui_runs/mcp_webui.log)

stdout 只输出 MCP 协议消息;人类可读日志一律走 stderr。
'''
import io
from copy import deepcopy
from pathlib import Path
from seethrough.config import SUBMIT_PARAMETER_SCHEMA
import json
import os
import os.path as osp
import sys
import time
import urllib.error
import urllib.request
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = str(PROJECT_ROOT)
BASE = os.environ.get('SEETHROUGH_WEBUI', 'http://127.0.0.1:8765').rstrip('/')
AUTOSTART = os.environ.get('SEETHROUGH_MCP_AUTOSTART', '1') not in ('0', 'false', 'False')
SERVER_INFO = {'name': 'see-through-fast', 'version': '1.0.0'}


def log(msg):
    print(f'[mcp] {msg}', file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# WebUI HTTP 客户端(urllib)
# ---------------------------------------------------------------------------
def _http(method, path, fields=None, files=None, timeout=60):
    url = BASE + path
    data = None
    headers = {}
    if files:
        boundary = uuid.uuid4().hex
        buf = io.BytesIO()
        for k, v in (fields or {}).items():
            buf.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode('utf-8'))
        for k, (fn, blob) in files.items():
            buf.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; '
                      f'filename="{fn}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode('utf-8'))
            buf.write(blob)
            buf.write(b'\r\n')
        buf.write(f'--{boundary}--\r\n'.encode('utf-8'))
        data = buf.getvalue()
        headers['Content-Type'] = f'multipart/form-data; boundary={boundary}'
    elif fields:
        from urllib.parse import urlencode
        data = urlencode(fields).encode()
        headers['Content-Type'] = 'application/x-www-form-urlencoded'
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def _ensure_webui():
    '''WebUI 可达性检查;不可达且允许时自动拉起并等待就绪'''
    try:
        _http('GET', '/api/state', timeout=5)
        return
    except Exception as e:
        if not AUTOSTART:
            raise RuntimeError(f'WebUI 不可达({BASE});请先运行 start.bat 或 python webui.py,'
                               '或设 SEETHROUGH_MCP_AUTOSTART=1 允许自动拉起') from e
    log(f'WebUI 不可达,自动拉起({BASE})')
    port = BASE.rsplit(':', 1)[-1].split('/')[0] if ':' in BASE else '8765'
    logp = osp.join(APP_DIR, 'webui_runs', 'mcp_webui.log')
    os.makedirs(osp.dirname(logp), exist_ok=True)
    flags = 0
    if os.name == 'nt':
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    with open(logp, 'ab') as lf:
        import subprocess
        subprocess.Popen([sys.executable, str(PROJECT_ROOT / 'webui.py'), '--port', port],
                         cwd=APP_DIR, stdout=lf, stderr=lf, creationflags=flags)
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            _http('GET', '/api/state', timeout=5)
            log('WebUI 已就绪')
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f'自动拉起 WebUI 失败(90s 未就绪),查看 {logp}')


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------
def _abstract_job(j):
    return {'id': j.get('id'), 'status': j.get('status'), 'progress': j.get('progress'),
            'stage': j.get('stage'), 'files': j.get('files'),
            'error': j.get('error'), 'memory': j.get('memory'),
            'results': [{'name': r.get('name')} for r in (j.get('results') or [])]}


def tool_recommend(a):
    return _http('GET', '/api/recommend')


def tool_submit(a):
    images = a.get('images') or []
    if not images:
        raise ValueError('images 不能为空(本地图片路径数组)')
    for p in images:
        if not osp.isfile(osp.abspath(p)):
            raise FileNotFoundError(osp.abspath(p))
    # 未显式指定的关键参数按本机显存推荐补齐(直连 HTTP API 时 nf4 缺省为 bf16,16GB 卡易 OOM)
    rec = {}
    if not any(a.get(k) is not None for k in ('nf4', 'resolution', 'resolution_depth')):
        try:
            rec = _http('GET', '/api/recommend', timeout=15)
        except Exception:
            rec = {}
    a = dict(a)
    for k in ('nf4', 'resolution', 'resolution_depth'):
        if a.get(k) is None and k in rec:
            a[k] = rec[k]
    boundary = uuid.uuid4().hex
    buf = io.BytesIO()
    values = {key: a[key] for key in SUBMIT_PARAMETER_SCHEMA if key in a}
    values.setdefault('attention', 'auto')
    values.setdefault('activation_chunk_size', 1024)
    values.setdefault('vram_trace', False)
    # Identity checks preserve explicit numeric zero and boolean false.
    fields = {key: ('1' if value is True else '0' if value is False else value)
              for key, value in values.items() if value is not None and value != ''}
    for k, v in fields.items():
        buf.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode('utf-8'))
    for p in images:
        p = osp.abspath(p)
        with open(p, 'rb') as f:
            blob = f.read()
        buf.write(f'--{boundary}\r\nContent-Disposition: form-data; name="files"; '
                  f'filename="{osp.basename(p)}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode('utf-8'))
        buf.write(blob)
        buf.write(b'\r\n')
    buf.write(f'--{boundary}--\r\n'.encode('utf-8'))
    req = urllib.request.Request(
        BASE + '/api/submit', data=buf.getvalue(),
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}, method='POST')
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read().decode('utf-8'))
    return {'job_id': out.get('id'), 'note': '任务已入队(单 GPU 串行);用 wait/status 跟踪'}


def _get_job(job_id):
    return _http('GET', f'/api/job/{job_id}')


def tool_status(a):
    if not a.get('job_id'):
        raise ValueError('job_id 必填')
    j = _get_job(a['job_id'])
    out = _abstract_job(j)
    out['results'] = j.get('results') or []
    return out


def tool_wait(a):
    if not a.get('job_id'):
        raise ValueError('job_id 必填')
    timeout = int(a.get('timeout_s') or 900)
    poll = max(1, int(a.get('poll_s') or 3))
    deadline = time.time() + timeout
    j = None
    while True:
        j = _get_job(a['job_id'])
        if j.get('status') != 'running':
            break
        if time.time() > deadline:
            return {'job_id': a['job_id'], 'status': 'timeout',
                    'progress': j.get('progress'), 'stage': j.get('stage'),
                    'note': f'{timeout}s 内未完成,可继续 wait'}
        time.sleep(poll)
    out = _abstract_job(j)
    out['results'] = j.get('results') or []
    out['seconds'] = round(j.get('t1', 0) - j.get('t0', 0), 1)
    return out


def tool_jobs(a):
    state = _http('GET', '/api/state')
    jobs = (state.get('jobs') or [])[-int(a.get('limit') or 10):]
    return {'jobs': [_abstract_job(j) for j in jobs]}


def tool_artifacts(a):
    if not a.get('job_id'):
        raise ValueError('job_id 必填')
    j = _get_job(a['job_id'])
    if j.get('status') != 'done':
        return {'job_id': a['job_id'], 'status': j.get('status'),
                'note': '任务未完成,暂无产物'}
    out = []
    # 导出任务的产物写在父任务目录(自身无目录),本地路径按父任务推导
    root = osp.join(APP_DIR, 'webui_runs', j.get('parent') or a['job_id'], 'out')
    for r in j.get('results') or []:
        ent = {'name': r.get('name')}
        for k in ('psd', 'depth', 'json', 'preview', 'sheet'):
            u = r.get(k)
            if not u:
                continue
            ent[k] = {'url': BASE + u, 'path': osp.join(root, u.split('/out/', 1)[-1].replace('/', os.sep))}
        if r.get('viewer'):
            ent['viewer'] = BASE + r['viewer']
        out.append(ent)
    return {'job_id': a['job_id'], 'artifacts': out}


def tool_export(a):
    '''拆图完成后按需导出:从任务落盘部件按目标画布/超分重建 PSD(入队串行)。'''
    job_id = a.get('job_id')
    if not job_id:
        raise ValueError('job_id 不能为空')
    src = a.get('src')
    if not src:
        j = _http('GET', f'/api/job/{job_id}', timeout=15)
        files = j.get('files') or []
        if not files:
            raise ValueError('任务没有输入图片,无法确定 src')
        src = Path(files[0]).stem
    fields = {'src': src,
              'export_size': a.get('export_size', 2048),
              'upscaler': a.get('upscaler', 'off')}
    fields = {k: v for k, v in fields.items() if v is not None}
    out = _http('POST', f'/api/job/{job_id}/export', fields=fields, timeout=60)
    return {'export_job_id': out.get('id'), 'job_id': job_id, 'src': src,
            'note': '导出已入队(单 GPU 串行);用 wait/status 以 export_job_id 跟踪,'
                    '产物写回原任务 out 目录,artifacts 可取路径'}


TOOLS = {
    'recommend': ('按本机显存返回推荐配置(resolution/resolution_depth/nf4)', tool_recommend, {}),
    'submit': ('提交图片开始分层 PSD 推理(入队串行执行)。images=本地图片路径数组,其余参数可选',
               tool_submit, {'type': 'object',
                             'properties': {'images': {'type': 'array', 'items': {'type': 'string'}},
                                            **deepcopy(SUBMIT_PARAMETER_SCHEMA)},
                             'required': ['images']}),
    'status': ('查询任务状态与结果摘要', tool_status,
               {'type': 'object', 'properties': {'job_id': {'type': 'string'}}, 'required': ['job_id']}),
    'export': ('拆图完成后按需导出 PSD:job_id 必填;src 留空取第一张图;export_size 目标画布'
               '(默认 2048;64 倍数,最大 8192;0 = 同推理分辨率,无超分时直接复用现成 PSD);'
               'upscaler=off/cugan/seedvr2(默认 off)',
               tool_export,
               {'type': 'object',
                'properties': {'job_id': {'type': 'string'}, 'src': {'type': 'string'},
                               'export_size': {'type': 'integer'},
                               'upscaler': {'type': 'string', 'enum': ['off', 'cugan', 'seedvr2']}},
                'required': ['job_id']}),
    'wait': ('阻塞等待任务完成(默认 900s 超时,3s 轮询)', tool_wait,
             {'type': 'object', 'properties': {'job_id': {'type': 'string'},
                                               'timeout_s': {'type': 'integer'},
                                               'poll_s': {'type': 'integer'}},
              'required': ['job_id']}),
    'jobs': ('列出最近任务', tool_jobs,
             {'type': 'object', 'properties': {'limit': {'type': 'integer'}}}),
    'artifacts': ('取已完成任务产物的本地绝对路径与下载 URL', tool_artifacts,
                  {'type': 'object', 'properties': {'job_id': {'type': 'string'}}, 'required': ['job_id']}),
}


# ---------------------------------------------------------------------------
# stdio JSON-RPC 主循环
# ---------------------------------------------------------------------------
def _send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def _result(rid, result):
    _send({'jsonrpc': '2.0', 'id': rid, 'result': result})


def _error(rid, code, message):
    _send({'jsonrpc': '2.0', 'id': rid, 'error': {'code': code, 'message': message}})


def handle(msg):
    rid = msg.get('id')
    method = msg.get('method', '')
    if rid is None:            # 通知(notification):initialized / cancelled 等,无需应答
        return
    if method == 'initialize':
        pv = msg.get('params', {}).get('protocolVersion', '2025-06-18')
        _result(rid, {'protocolVersion': pv, 'capabilities': {'tools': {}}, 'serverInfo': SERVER_INFO})
    elif method == 'ping':
        _result(rid, {})
    elif method == 'tools/list':
        _result(rid, {'tools': [
            {'name': n, 'description': d, 'inputSchema': s} for n, (d, _, s) in TOOLS.items()]})
    elif method == 'tools/call':
        p = msg.get('params') or {}
        name = p.get('name')
        if name not in TOOLS:
            _error(rid, -32602, f'unknown tool: {name}')
            return
        try:
            _ensure_webui()
            out = TOOLS[name][1](p.get('arguments') or {})
            _result(rid, {'content': [{'type': 'text', 'text': json.dumps(out, ensure_ascii=False, indent=2)}]})
        except Exception as e:
            _result(rid, {'content': [{'type': 'text', 'text': f'{type(e).__name__}: {e}'}], 'isError': True})
    elif method.startswith('resources/') or method.startswith('prompts/'):
        _error(rid, -32601, f'method not found: {method}')
    else:
        _error(rid, -32601, f'method not found: {method}')


def main():
    # MCP 协议统一 UTF-8;surrogateescape 保证任意客户端字节可往返不崩
    sys.stdout.reconfigure(encoding='utf-8', errors='surrogateescape')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    sys.stdin.reconfigure(encoding='utf-8', errors='surrogateescape')
    log(f'see-through-fast MCP 服务器启动,WebUI={BASE},autostart={AUTOSTART}')
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            handle(json.loads(line))
        except Exception as e:
            log(f'消息处理异常: {e}')


if __name__ == '__main__':
    main()
