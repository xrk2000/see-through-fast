'''SeedVR2 超分 subprocess 隔离(默认开)。

为什么:SeedVR2 加载会在主机留下 ~13-15 GB 的 CUDA/驱动级内存(cuDNN/cuBLAS
工作区、pinned 缓冲、WDDM 映射等),这部分**进程内无法回收**——实测
``del model`` + ``gc.collect()`` + ``torch.cuda.empty_cache()`` 回收量为 0;
且每轮"加载→超分→释放"再净涨 ~5.5 GB(轮1 残留 13.45 GB、轮2 18.90 GB)。
WebUI 是与推理/LayerDiff/Marigold 共用的长驻进程,累积若干轮后整机
MemoryError(werkzeug 连 10 MB socket read 都分配不出),WebUI 随之退出。

唯一能彻底归还这部分内存的时机是**进程退出**。故本模块把 SeedVR2 放进
spawn 出的子进程:子进程退出即由 OS 一次性回收其全部内存;子进程内若 OOM/
崩溃,父进程(WebUI)只收到一条"超分失败",本体存活。

worker 只加载一次模型、按部件逐个服务超分请求(请求/响应经 Pipe 传 numpy);
父进程 ``close_worker`` 关闭即终止子进程。父进程意外退出时 Pipe 断开,worker
的 ``recv`` 抛 EOFError 自行结束,不留孤儿占着显存。

开关 ``SEETHROUGH_SEEDVR2_SUBPROCESS=0`` 回退进程内加载(旧行为,调试用;
此时仍有上述累积泄漏风险)。

子进程的 stdout/stderr 会经同一 Pipe 以 ``('log', line)`` 消息回传(tqdm 进度
条片段在子进程侧过滤),父进程转发给 log_cb(WebUI 写任务日志,便于看到
"装载中/分块推理"的真实进度与崩溃时的最后输出);无 log_cb 时回显到父进程
stderr(控制台行为与旧版一致)。子进程异常终止时,错误消息带上真实退出码
(先 join 再读)与其最后输出行——否则死因(如 MemoryError)只存在于父进程
看不见的控制台里。
'''
import os
import re
import sys
import traceback
from collections import deque

SUBPROCESS_ENV = 'SEETHROUGH_SEEDVR2_SUBPROCESS'

# tqdm/进度条片段特征(EulerSampler 等):这些行高频重绘,不进日志
_PROGRESS_LINE = ('%|', 'it/s]', 's/it]', 'B/s]')


def subprocess_enabled():
    '''是否把 SeedVR2 超分放进子进程(默认开;显式 =0 关)。'''
    return os.environ.get(SUBPROCESS_ENV, '1') != '0'


def _is_progress_fragment(line):
    return any(mark in line for mark in _PROGRESS_LINE)


class _ChildLogPipe:
    '''子进程侧:把 stdout/stderr 的行拆出并以 ('log', line) 发给父进程。

    tqdm 用 \\r 无换行地原地重绘,故按 [\\r\\n] 切分;进度条片段直接丢弃。
    write 失败(Pipe 断)时静默——日志转发绝不反向影响推理本身。
    '''

    def __init__(self, conn):
        self._conn = conn
        self._buf = ''

    def write(self, text):
        self._buf += text
        parts = re.split(r'[\r\n]+', self._buf)
        self._buf = parts.pop()
        for line in parts:
            line = line.strip()
            if not line or _is_progress_fragment(line):
                continue
            try:
                self._conn.send(('log', line))
            except Exception:
                pass
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


def _ring_tail(ring, n=12):
    '''ring 缓冲最后 n 行,拼进错误消息(死因可诊断)。'''
    lines = [l for l in list(ring)[-n:] if l]
    return ' ⏎ '.join(lines) if lines else '(子进程无输出)'


def _default_log_sink(line):
    '''无 log_cb(如 CLI/冒烟)时回显到父进程 stderr,保持控制台可见性。'''
    try:
        sys.stderr.write(line + '\n')
        sys.stderr.flush()
    except Exception:
        pass


def _recv_dispatch(conn, want, log_sink, ring):
    '''收消息直到出现 want 集合中的类型;'log' 行入 ring 并转发,其余忽略。

    Pipe 断开(子进程死亡)时 recv 抛 EOFError/OSError 由调用方处理。
    '''
    while True:
        msg = conn.recv()
        if msg and msg[0] == 'log':
            line = msg[1]
            ring.append(line)
            try:
                log_sink(line)
            except Exception:
                pass
            continue
        if msg and msg[0] in want:
            return msg


def _vram_housekeeping(conn):
    '''每次请求后清 CUDA 缓存并报显存水位。

    8192 导出逐部件形状各异,torch 缓存分配器的碎片会让后续**更小**的块在
    显存总量足够时也分配失败(实测:先成功 1.8MP 块,之后 1.35MP 块 CUDA
    OOM)。请求间清空缓存可把碎片压回;失败绝不影响推理本身。
    '''
    try:
        import torch
        if not torch.cuda.is_available():
            return
        torch.cuda.empty_cache()
        alloc = torch.cuda.memory_allocated() / 2 ** 20
        reserved = torch.cuda.memory_reserved() / 2 ** 20
        conn.send(('log', f'[vram] 清缓存后 alloc {alloc:.0f} MB / reserved {reserved:.0f} MB'))
    except Exception:
        pass


def _serve_loop(conn, sr_fn):
    '''逐个服务 (ext, size) 超分请求,直到收到 close 或 Pipe 断开(父进程退出)。

    sr_fn 契约同父进程:(ext float32 [0,1] (h,w,3), (th, tw)) -> float32 [0,1]。
    任何异常都以 ('err', 文本) 回传,不让子进程静默死;Pipe 断开即结束循环。
    每次请求后做显存清理(_vram_housekeeping)。抽成独立函数便于用假 conn/
    假 sr_fn 单测协议(不需 GPU 与权重)。
    '''
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        if not msg or msg[0] == 'close':
            break
        _, ext, size = msg
        try:
            out = sr_fn(ext, (int(size[0]), int(size[1])))
            conn.send(('ok', out))
        except BaseException as exc:  # noqa: BLE001 - 任何失败都上报
            tb = traceback.format_exc(limit=6).strip().splitlines()
            tail = ' ⏎ '.join(tb[-3:]) if tb else ''
            payload = f'{type(exc).__name__}: {exc}'
            if tail:
                payload = f'{payload} | {tail}'
            try:
                conn.send(('err', payload))
            except BaseException:
                break
        _vram_housekeeping(conn)


def _worker(conn, model_dir):
    '''子进程主循环:载入一次 SeedVR2,逐个服务超分请求。

    不走 load_export_upscaler(那会再 spawn 一层子进程),直接用底层函数。
    stdout/stderr 先接管为 Pipe 转发(父进程任务日志可见,含装载与推理进度);
    模型加载失败也回传父进程转成"超分失败"。
    '''
    sys.stdout = _ChildLogPipe(conn)
    sys.stderr = _ChildLogPipe(conn)
    try:
        from .runtime.bootstrap import configure_allocator
        configure_allocator()  # 与主进程一致:Windows 上限制大缓存块拆分
        from .sr_seedvr2 import load_seedvr2, seedvr2_bbox

        runner = load_seedvr2(model_dir)
        conn.send(('ready', 'SeedVR2-3B'))
        _serve_loop(conn, lambda ext, size: seedvr2_bbox(runner, ext, size))
    except BaseException as exc:  # noqa: BLE001 - 模型加载失败也要通知父进程
        tb = traceback.format_exc(limit=6).strip().splitlines()
        tail = ' ⏎ '.join(tb[-3:]) if tb else ''
        payload = f'{type(exc).__name__}: {exc}' + (f' | {tail}' if tail else '')
        try:
            conn.send(('err', payload))
        except BaseException:
            pass
    finally:
        try:
            conn.close()
        except BaseException:
            pass


def spawn_worker(model_dir=None, log_cb=None):
    '''spawn SeedVR2 子进程并等待模型载入;返回 (proxy_sr_fn, handle, label)。

    proxy_sr_fn 的契约与 sr_common 的 sr_fn 一致:(ext float32 [0,1] (h,w,3),
    (th, tw)) -> float32 [0,1] (th,tw,3)。log_cb(line) 接收子进程日志行
    (WebUI 写任务日志;缺省回显到本进程 stderr)。子进程启动/载入失败即抛
    RuntimeError,消息带退出码与子进程最后输出。
    '''
    import multiprocessing as mp

    log_sink = log_cb if log_cb is not None else _default_log_sink
    ring = deque(maxlen=120)

    ctx = mp.get_context('spawn')
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_worker, args=(child_conn, model_dir),
                       name='seedvr2-sr-worker', daemon=True)
    proc.start()
    child_conn.close()  # 父进程只持 parent_conn

    try:
        msg = _recv_dispatch(parent_conn, ('ready', 'err'), log_sink, ring)
    except (EOFError, OSError):
        proc.join(timeout=5)
        _quiet_close(parent_conn)
        raise RuntimeError(
            f'SeedVR2 超分子进程未能启动(退出码 {proc.exitcode}),可能是显存/内存不足;'
            f'子进程最后输出: {_ring_tail(ring)}。'
            f'可设 {SUBPROCESS_ENV}=0 回退进程内模式排查。')
    if msg[0] == 'err':
        _quiet_close(parent_conn)
        proc.join(timeout=5)
        raise RuntimeError(f'SeedVR2 超分子进程载入模型失败:{msg[1]}')
    label = msg[1]

    def proxy_sr(ext, size):
        try:
            parent_conn.send(('sr', ext, (int(size[0]), int(size[1]))))
            msg = _recv_dispatch(parent_conn, ('ok', 'err'), log_sink, ring)
        except (EOFError, OSError):
            proc.join(timeout=3)  # 先收尸再读退出码,避免恒为 None
            code = proc.exitcode
            _quiet_close(parent_conn)
            handle['conn'] = None
            raise RuntimeError(
                f'SeedVR2 超分子进程异常终止(退出码 {code}),可能是显存/内存不足或部件过大;'
                f'子进程最后输出: {_ring_tail(ring)}。'
                f'可设 {SUBPROCESS_ENV}=0 回退进程内模式排查。')
        if msg[0] == 'err':
            raise RuntimeError(f'SeedVR2 超分失败:{msg[1]}')
        return msg[1]

    handle = {'proc': proc, 'conn': parent_conn, 'ring': ring}
    return proxy_sr, handle, label


def _quiet_close(conn):
    try:
        conn.close()
    except BaseException:
        pass


def close_worker(handle):
    '''关闭子进程(发 close + 关闭 Pipe + join;超时则 terminate)。幂等。'''
    if not handle:
        return
    conn = handle.get('conn')
    proc = handle.get('proc')
    if conn is not None:
        try:
            conn.send(('close',))
        except BaseException:
            pass
        _quiet_close(conn)
        handle['conn'] = None
    if proc is not None:
        proc.join(timeout=15)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        handle['proc'] = None