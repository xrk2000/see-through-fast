"""一键环境安装的 CUDA 轮子决策(纯标准库,装 torch 之前运行)。

按 nvidia-smi 的 GPU 型号 + 驱动版本选择 PyTorch wheel 索引:
  50 系(Blackwell): 驱动 >=581 用 cu130(本仓库 constraints 实测),572-580 用 cu128
  40 系(Ada):       驱动 >=572 用 cu128,560-571 用 cu126
  其他 NVIDIA 卡:   警告"未验证",按驱动 >=572 分 cu128/cu126
  无 NVIDIA 卡或驱动 <560: 报错退出(exit 1),因为本项目没有 CPU 推理路径

用法:
  python tools/cuda_detect.py --quiet    只输出索引 token(如 cu130),供 bat 解析
  python tools/cuda_detect.py --summary  输出一行中文摘要,供 bat 显示
  python tools/cuda_detect.py --check    校验当前解释器已装 torch 的 CUDA 版本与驱动是否匹配
  python tools/cuda_detect.py            输出 ASCII JSON(机器可读)
"""
import importlib
import json
import platform
import re
import subprocess
import sys

# Windows WMI fail-fast:WMI 服务挂死时导入链(numpy.testing 经 platform.machine()
# -> _wmi_query)会无限阻塞,start.bat 门禁卡死;查询失败 platform 自动回退环境
# 变量,不影响 machine() 结果。SEETHROUGH_WMI_GUARD=0 可关闭(诊断 WMI 用)。
import os as _os

if _os.name == 'nt' and _os.environ.get('SEETHROUGH_WMI_GUARD', '1') != '0' \
        and hasattr(platform, '_wmi_query'):
    def _wmi_query_fail_fast(*_a, **_k):
        raise OSError('WMI disabled by cuda_detect fail-fast guard')

    platform._wmi_query = _wmi_query_fail_fast

# torch 2.10.0 在三个索引均有 Windows 轮子;torchvision 0.25.0 与之配套
TORCH = '2.10.0'
TORCHVISION = '0.25.0'

# start.bat 启动门禁依赖的最小集合(--check-deps 时逐个真实导入,与旧探测语义一致)
REQUIRED_DEPS = ('torch', 'flask', 'tqdm', 'PIL', 'cv2', 'psd_tools')


def run_nvidia_smi():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return out.stdout.strip().splitlines()[0]


def parse(smi_line):
    name, _, driver = smi_line.partition(',')
    major = int(driver.split('.')[0])
    return name.strip(), driver.strip(), major


def decide(smi_line):
    '''返回 (index, 警告或空串);不可安装的情况抛 ValueError(中文)。'''
    name, driver, major = parse(smi_line)
    if 'NVIDIA' not in name.upper():
        raise ValueError(f'未检测到 NVIDIA 显卡(nvidia-smi 报: {name!r});本项目需要 CUDA,无 CPU 推理路径')
    if major < 560:
        raise ValueError(
            f'驱动 {driver} 过旧(CUDA 12.6 需要 >=560):请到 https://www.nvidia.com/drivers 升级最新 GeForce 驱动后重跑')
    is_50 = re.search(r'RTX\s*5\d{2,3}', name) is not None
    is_40 = re.search(r'RTX\s*4\d{2,3}', name) is not None
    if is_50:
        return ('cu130' if major >= 581 else 'cu128'), ''
    if is_40:
        return ('cu128' if major >= 572 else 'cu126'), ''
    index = 'cu128' if major >= 572 else 'cu126'
    return index, f'GPU {name} 不在 40/50 系验证范围内,按驱动选 {index},如失败请用 --cuda 手动指定'


# torch 所用 CUDA 运行时 -> 最低驱动主版本(CUDA 运行时随 wheel 打包,驱动只需"够新":前向兼容)
MIN_DRIVER = {'12.6': 560, '12.8': 572, '13.0': 581}


def check_compat(smi_line, torch_cuda, torch_version):
    '''返回 (ok, 中文说明):当前驱动是否满足已装 torch 的 CUDA 运行时要求。'''
    name, driver, major = parse(smi_line)
    required = MIN_DRIVER.get(torch_cuda)
    if required is None:
        return True, f'{name} · 驱动 {driver} · torch {torch_version}(CUDA {torch_cuda},未知最低驱动要求,放行)'
    if major < required:
        return False, (f'{name} 的驱动 {driver} 低于 torch {torch_version}(CUDA {torch_cuda})要求的 {required}:'
                       f'请到 https://www.nvidia.com/drivers 升级最新驱动后重试;'
                       f'全量包无法用旧驱动降级,可改用轻量包并 install_env.bat --cuda '
                       f'{126 if torch_cuda == "12.8" else 128}')
    return True, f'{name} · 驱动 {driver} · torch {torch_version} 匹配'


def _main_check(smi_line):
    '''--check:校验当前解释器已装 torch 的 CUDA 运行时与本机驱动是否匹配(供 start.bat 首启门禁)。
    torch 未安装时直接放行(由安装流程负责)。'''
    try:
        import torch
    except ImportError:
        return 0, '[cuda-check] 未安装 torch,跳过匹配检查'
    cuda = torch.version.cuda or 'unknown'
    ok, msg = check_compat(smi_line, cuda, torch.__version__)
    return (0 if ok else 1), f'[cuda-check] {msg}'


def _deps_missing(required=REQUIRED_DEPS):
    '''返回导入失败的依赖名;全部可导入时返回 None。真实导入以捕获损坏安装。'''
    for name in required:
        try:
            importlib.import_module(name)
        except Exception:
            return name
    return None


def main(argv):
    quiet = '--quiet' in argv
    summary = '--summary' in argv
    check = '--check' in argv
    try:
        line = run_nvidia_smi()
        if line is None:
            raise ValueError('找不到 nvidia-smi:请安装/更新 NVIDIA 驱动(https://www.nvidia.com/drivers)')
        index, warning = decide(line)
        gpu, driver, _ = parse(line)
    except ValueError as e:
        try:
            print(f'[cuda-detect] 错误: {e}', file=sys.stderr)
        except UnicodeEncodeError:
            print(f'[cuda-detect] 错误: {e!r}', file=sys.stderr)
        return 1
    if check:
        if '--check-deps' in argv:
            missing = _deps_missing()
            if missing is not None:
                # 退出码 3 = 缺依赖(start.bat 据此安装 requirements 后重检)
                try:
                    print(f'[deps] 缺少依赖: {missing}')
                except UnicodeEncodeError:
                    print(f'[deps] missing: {missing!r}')
                return 3
        code, msg = _main_check(line)
        try:
            print(msg)
        except UnicodeEncodeError:
            print(f'{msg!r}')
        return code
    if quiet:
        print(index)
    elif summary:
        print(f'GPU: {gpu} · 驱动 {driver} → {index} (torch {TORCH} / torchvision {TORCHVISION})')
        if warning:
            print(f'注意: {warning}')
    else:
        # ensure_ascii=True: 输出为纯 ASCII,任何代码页的终端/bat 管道都不会乱码
        info = {'index': index, 'torch': TORCH, 'torchvision': TORCHVISION,
                'gpu': gpu, 'driver': driver, 'warning': warning}
        print(json.dumps(info))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
