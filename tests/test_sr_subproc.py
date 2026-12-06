'''SeedVR2 超分子进程隔离:开关/服务循环协议/worker 句柄释放/装载接线。

只覆盖不需要 GPU 与真实权重的逻辑(spawn/IPC 的真实闭环由 out/ 冒烟脚本验证):
- subprocess_enabled 的环境开关语义(默认开,显式 =0 关);
- _serve_loop 的请求/响应/错误/close/EOF 协议(假 conn + 假 sr_fn),
  错误负载附带 traceback 尾(死因可诊断);
- _ChildLogPipe 的行切分/进度条过滤(子进程 stdout/stderr 转发);
- _recv_dispatch 的 log 消息穿插分发与 ring 缓冲;
- close_worker 对 None/空句柄的幂等安全;
- load_export_upscaler('seedvr2') 在开关开启时走 spawn_worker、释放时走
  close_worker(按句柄 dict 类型识别,不依赖开关 env),log_cb 贯通。
'''
import numpy as np

from seethrough import sr_subproc


class _FakeConn:
    '''最小 Pipe 替身:inbox 供 recv,inbox 空则抛 EOFError;outbox 收集 send。'''

    def __init__(self, inbox=()):
        self.inbox = list(inbox)
        self.outbox = []
        self.closed = False

    def recv(self):
        if not self.inbox:
            raise EOFError('fake eof')
        return self.inbox.pop(0)

    def send(self, msg):
        self.outbox.append(msg)

    def close(self):
        self.closed = True


# ---------------------------------------------------------------- 开关语义

def test_subprocess_enabled_default_on_and_env_off(monkeypatch):
    monkeypatch.delenv(sr_subproc.SUBPROCESS_ENV, raising=False)
    assert sr_subproc.subprocess_enabled() is True
    monkeypatch.setenv(sr_subproc.SUBPROCESS_ENV, '0')
    assert sr_subproc.subprocess_enabled() is False
    monkeypatch.setenv(sr_subproc.SUBPROCESS_ENV, '1')
    assert sr_subproc.subprocess_enabled() is True


# ---------------------------------------------------------------- 服务循环协议

def test_serve_loop_returns_ok_for_sr_request(monkeypatch):
    monkeypatch.setattr(sr_subproc, '_vram_housekeeping', lambda conn: None)
    ext = np.zeros((4, 4, 3), np.float32)
    conn = _FakeConn([('sr', ext, (8, 8)), ('close',)])
    seen = {}

    def sr_fn(e, size):
        seen['ext'] = e
        seen['size'] = size
        return np.ones((8, 8, 3), np.float32)

    sr_subproc._serve_loop(conn, sr_fn)
    assert seen['size'] == (8, 8)
    assert np.array_equal(seen['ext'], ext)
    assert len(conn.outbox) == 1
    status, payload = conn.outbox[0]
    assert status == 'ok'
    assert payload.shape == (8, 8, 3)


def test_serve_loop_reports_error_with_traceback_tail_and_keeps_serving(monkeypatch):
    monkeypatch.setattr(sr_subproc, '_vram_housekeeping', lambda conn: None)
    conn = _FakeConn([('sr', None, (8, 8)), ('sr', None, (4, 4)), ('close',)])

    def sr_fn(e, size):
        if size == (8, 8):
            raise MemoryError('模拟显存/内存不足')
        return np.zeros((4, 4, 3), np.float32)

    sr_subproc._serve_loop(conn, sr_fn)
    assert [s for s, _ in conn.outbox] == ['err', 'ok']
    err = conn.outbox[0][1]
    assert 'MemoryError' in err and '|' in err, '错误负载应带 traceback 尾'


def test_serve_loop_stops_on_close_without_calling_sr():
    conn = _FakeConn([('close',)])
    calls = []
    sr_subproc._serve_loop(conn, lambda e, s: calls.append(1))
    assert calls == []
    assert conn.outbox == []


def test_serve_loop_runs_vram_housekeeping_after_each_request(monkeypatch):
    '''每次请求(无论成败)后清显存缓存:8192 导出的碎片累积防护。'''
    cleaned = []
    monkeypatch.setattr(sr_subproc, '_vram_housekeeping', cleaned.append)
    conn = _FakeConn([('sr', None, (8, 8)), ('close',)])
    sr_subproc._serve_loop(conn, lambda e, s: None)
    assert cleaned == [conn], '每个请求后应清一次缓存'


def test_serve_loop_stops_quietly_on_eof():
    conn = _FakeConn([])  # recv 立即 EOFError(父进程已退出)
    sr_subproc._serve_loop(conn, lambda e, s: None)  # 不应抛异常
    assert conn.outbox == []


# ---------------------------------------------------------------- 子进程日志转发

def test_child_log_pipe_splits_lines_and_filters_progress_bars():
    conn = _FakeConn()
    pipe = sr_subproc._ChildLogPipe(conn)
    n = pipe.write('Loading model_weight: 3b_fp8\n🎬 Batch 1/1\r\n')
    assert n == len('Loading model_weight: 3b_fp8\n🎬 Batch 1/1\r\n')
    tqdm_bar = 'EulerSampler:  50%|█████ | 1/2 [00:00<00:00, 1.68it/s]'
    pipe.write(tqdm_bar + '\r')  # tqdm 原地重绘片段应被过滤
    assert [m for m in conn.outbox] == [
        ('log', 'Loading model_weight: 3b_fp8'),
        ('log', '🎬 Batch 1/1'),
    ], '进度条片段不得进日志'


def test_child_log_pipe_buffers_partial_line_across_writes():
    conn = _FakeConn()
    pipe = sr_subproc._ChildLogPipe(conn)
    pipe.write('abc')  # 无行结束符:暂存
    assert conn.outbox == []
    pipe.write('def\n')
    assert conn.outbox == [('log', 'abcdef')]


def test_recv_dispatch_forwards_logs_and_returns_target_kind():
    from collections import deque
    conn = _FakeConn([('log', 'line-a'), ('log', 'line-b'), ('err', 'boom')])
    ring = deque(maxlen=10)
    got = []
    msg = sr_subproc._recv_dispatch(conn, ('err',), got.append, ring)
    assert msg == ('err', 'boom')
    assert got == ['line-a', 'line-b'] and list(ring) == ['line-a', 'line-b']


def test_recv_dispatch_tolerates_sink_errors():
    from collections import deque
    conn = _FakeConn([('log', 'x'), ('ok', 1)])
    ring = deque(maxlen=10)

    def bad_sink(line):
        raise RuntimeError('sink 挂了也不能影响推理')

    msg = sr_subproc._recv_dispatch(conn, ('ok',), bad_sink, ring)
    assert msg == ('ok', 1) and list(ring) == ['x']


def test_ring_tail_reports_empty_and_caps_lines():
    from collections import deque
    assert sr_subproc._ring_tail(deque(maxlen=10)) == '(子进程无输出)'
    ring = deque([f'l{i}' for i in range(20)], maxlen=120)
    tail = sr_subproc._ring_tail(ring, n=5)
    assert 'l19' in tail and 'l15' in tail and 'l14' not in tail


# ---------------------------------------------------------------- 句柄释放安全

def test_close_worker_tolerates_none_and_empty_handles():
    sr_subproc.close_worker(None)
    sr_subproc.close_worker({})
    sr_subproc.close_worker({'proc': None, 'conn': None})
    # 二次关闭(已置 None)仍安全
    h = {'proc': None, 'conn': None}
    sr_subproc.close_worker(h)
    sr_subproc.close_worker(h)


# ---------------------------------------------------------------- 装载/释放接线

def test_seedvr2_load_uses_subprocess_and_release_closes_handle(monkeypatch):
    from seethrough import sr_common

    monkeypatch.setattr(sr_subproc, 'subprocess_enabled', lambda: True)
    fake_handle = {'proc': None, 'conn': None}
    spawn_calls = []
    monkeypatch.setattr(
        sr_subproc, 'spawn_worker',
        lambda model_dir=None, log_cb=None: (
            spawn_calls.append((model_dir, log_cb)),
            ((lambda e, s: None), fake_handle, 'SeedVR2-3B'))[-1])

    log_seen = []
    sr_fn, model, label = sr_common.load_export_upscaler('seedvr2', 'D:/m',
                                                         log_cb=log_seen.append)
    assert model is fake_handle, 'seedvr2 装载应返回子进程句柄'
    assert label == 'SeedVR2-3B'
    assert callable(sr_fn)
    assert spawn_calls == [('D:/m', log_seen.append)], 'log_cb 应贯通到 spawn_worker'

    closed = []
    monkeypatch.setattr(sr_subproc, 'close_worker', lambda h: closed.append(h))
    sr_common.release_export_upscaler(model, 'seedvr2')
    assert closed == [fake_handle], '释放应按句柄类型走 close_worker'


def test_seedvr2_release_dict_handle_ignores_switch_env(monkeypatch):
    # 句柄按 dict 类型识别:即使开关 env 在载入/释放之间被关掉,释放仍走 close_worker
    from seethrough import sr_common

    monkeypatch.setenv(sr_subproc.SUBPROCESS_ENV, '0')  # 释放时开关已关
    fake_handle = {'proc': None, 'conn': None}
    closed = []
    monkeypatch.setattr(sr_subproc, 'close_worker', lambda h: closed.append(h))
    sr_common.release_export_upscaler(fake_handle, 'seedvr2')
    assert closed == [fake_handle]