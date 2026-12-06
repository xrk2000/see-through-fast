'''一键更新项目(update.bat 调用,也可独立运行:python tools/update_project.py)。

混合两条路径:
- git:本目录是 git 仓库且 git 命令可用 → fetch + pull --ff-only。
  本地有未提交改动时:先确认,把受影响文件备份到 out/update_backup/<时间戳>/,
  再 git stash(文件备份 + stash 双保险);pull 失败自动 stash pop 回滚。
- zip:其余情况(无 .git / 无 git 命令 / --zip 强制)→ 下载 GitHub 源码 zip
  (直连 → gh-proxy 回退,与 install_env.bat 下载 uv 同款模式),按哈希对比,
  只覆盖有差异的文件,覆盖前同样备份。

两条路径都不触碰运行数据:.git/.venv/python/models/webui_runs/out/uv.exe 等
受保护目录与文件永不覆盖、不删除;本地多出来的文件不删(只盖不镜像)。

运行中的 update.bat 自身永不在本次运行内被覆盖(zip 模式写 update.bat.new
并提示;git 模式在 pull 前警告),否则 cmd 会从旧偏移继续读被替换的文件而错乱。

更新后:requirements.txt / requirements-sr.txt 有变化 → 提示重跑
install_env.bat / update_env.bat;seethrough/web/static 有变化 → 提示 Ctrl+F5。

参数:--yes 跳过确认 / --dry-run 只看将做什么 / --zip 强制 zip 模式。
'''
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = 'xrk2000/see-through-fast'  # 无 .git/config 可解析时的兜底仓库
BRANCH = 'main'
# 受保护的顶层目录/独立文件:运行数据与工具链,永不覆盖、不删除
PROTECTED_DIRS = {'.git', '.venv', 'python', 'models', 'webui_runs', 'out',
                  'node_modules', '__pycache__', '.pytest_cache'}
PROTECTED_FILES = {'uv.exe', 'uv.zip'}
BACKUP_ROOT = ROOT / 'out' / 'update_backup'
GIT_TIMEOUT = 120          # 秒:fetch/pull 等只读/写操作的上限
DOWNLOAD_TIMEOUT = 180     # 秒:zip 下载上限
REQUIREMENTS = ('requirements.txt', 'requirements-sr.txt')
STATIC_PREFIX = 'seethrough/web/static'


class UpdateError(RuntimeError):
    '''用户可操作的更新失败(打印中文消息后退出,不抛栈)。'''


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_remote_origin(repo_root: Path = ROOT) -> str | None:
    '''从 .git/config 解析 origin 的 owner/repo(不需要 git 命令)。

    支持 https://github.com/owner/repo(.git) 与 git@github.com:owner/repo.git;
    非 GitHub 远端或解析失败返回 None(由调用方决定兜底)。
    '''
    cfg = repo_root / '.git' / 'config'
    if not cfg.is_file():
        return None
    text = cfg.read_text(encoding='utf-8', errors='replace')
    sec = re.search(r'\[remote "origin"\](.*?)(?:\n\s*\[|\Z)', text, re.S)
    if not sec:
        return None
    m = re.search(r'url\s*=\s*(?:https?://(?:www\.)?github\.com/|git@github\.com:)'
                  r'([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?\s*$',
                  sec.group(1), re.M)
    return m.group(1) if m else None


def git_on_path() -> bool:
    return shutil.which('git') is not None


def is_git_repo() -> bool:
    return (ROOT / '.git').is_dir()


def run_git(args: list[str], *, timeout: int = GIT_TIMEOUT) -> subprocess.CompletedProcess:
    '''在仓库根执行 git;返回 CompletedProcess(调用方查 returncode)。'''
    return subprocess.run(['git', '-C', str(ROOT), *args],
                          capture_output=True, text=True, encoding='utf-8',
                          errors='replace', timeout=timeout)


def git_status_paths() -> list[str]:
    '''porcelain -z 的改动路径列表(含未跟踪;NUL 分隔免引号转义)。'''
    r = run_git(['status', '--porcelain', '-z'])
    if r.returncode != 0:
        raise UpdateError(f'git status 失败:{r.stderr.strip() or r.returncode}')
    paths, i = [], 0
    parts = r.stdout.split('\0')
    while i < len(parts):
        entry = parts[i]
        i += 1
        if len(entry) >= 3:
            paths.append(entry[3:])
            if entry[0] == 'R' and i < len(parts):
                paths.append(parts[i])  # rename:旧路径是紧随的下一个字段,一并备份
                i += 1
    return [p for p in paths if p]


def backup_files(rels: list[str], backup_dir: Path, *, dry: bool) -> int:
    '''把 rels(相对仓库根)复制到 backup_dir(保持相对路径);返回实际备份数。'''
    n = 0
    for rel in rels:
        src = ROOT / rel
        if not src.is_file():
            continue
        n += 1
        if dry:
            continue
        dst = backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return n


def plan_zip_updates(src_root: Path) -> list[tuple[str, str]]:
    '''对比 zip 解压树与本地:返回 [(相对路径, 'new'|'changed')]。

    受保护目录/文件跳过;内容相同的不算。
    '''
    out = []
    for f in sorted(src_root.rglob('*')):
        if not f.is_file():
            continue
        rel = f.relative_to(src_root)
        rel_s = rel.as_posix()
        if rel.parts[0] in PROTECTED_DIRS or rel_s in PROTECTED_FILES:
            continue
        if '..' in rel.parts or rel.is_absolute():
            continue
        dst = ROOT / rel
        if not dst.exists():
            out.append((rel_s, 'new'))
        elif _sha256(f) != _sha256(dst):
            out.append((rel_s, 'changed'))
    return out


def requirements_hints(before: dict[str, str], after: dict[str, str]) -> list[str]:
    hints = []
    if before.get('requirements.txt') != after.get('requirements.txt'):
        hints.append('requirements.txt 有变化:请重跑 install_env.bat 补装依赖(已装部分自动跳过)。')
    if before.get('requirements-sr.txt') != after.get('requirements-sr.txt'):
        hints.append('requirements-sr.txt 有变化:请重跑 update_env.bat 补装超分依赖。')
    return hints


def snapshot_requirements() -> dict[str, str]:
    snap = {}
    for name in REQUIREMENTS:
        p = ROOT / name
        if p.is_file():
            snap[name] = _sha256(p)
    return snap


def show_plan(plan: list[tuple[str, str]], *, dry: bool) -> None:
    new = [r for r, s in plan if s == 'new']
    changed = [r for r, s in plan if s == 'changed']
    print(f'[update] 将更新 {len(plan)} 个文件(新增 {len(new)} / 修改 {len(changed)})')
    for r in (changed + new)[:10]:
        print(f'    {r}')
    if len(plan) > 10:
        print(f'    ... 其余 {len(plan) - 10} 个')
    if dry:
        print('[dry-run] 未做任何改动。')


def confirm(plan: list[tuple[str, str]], *, yes: bool) -> bool:
    if yes:
        return True
    changed = [r for r, s in plan if s == 'changed']
    print(f'\n其中 {len(changed)} 个是本地已存在的文件,将被覆盖(覆盖前会备份到 {BACKUP_ROOT.relative_to(ROOT)}\\<时间戳>\\)。')
    try:
        ans = input('继续? [Y/N] ')
    except EOFError:
        return False
    return ans.strip().lower() in ('y', 'yes')


# ---------------------------------------------------------------------------
# zip 路径
# ---------------------------------------------------------------------------
def download_zip(dest: Path, repo: str, ref: str) -> None:
    url = f'https://github.com/{repo}/archive/refs/heads/{ref}.zip'
    urls = (url, f'https://gh-proxy.com/{url}')  # 与 install_env.bat 的 uv 下载同款回退
    last = ''
    for u in urls:
        print(f'[update] 尝试下载: {u}')
        try:
            req = urllib.request.Request(u, headers={'User-Agent': 'seethrough-update'})
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp, \
                    open(dest, 'wb') as f:
                shutil.copyfileobj(resp, f)
            return
        except Exception as e:  # noqa: BLE001 - 网络错误统一转中文提示
            last = f'{type(e).__name__}: {e}'
            print(f'    失败:{last}')
    raise UpdateError(
        f'GitHub 直连与 gh-proxy 均下载失败({last})。可检查网络后重试,'
        f'或手动下载 {repo} 的 {ref} 分支 zip 解压后手动覆盖代码文件'
        f'(勿动 .venv/models/webui_runs/out)。')


def apply_zip(src_root: Path, plan: list[tuple[str, str]]) -> int:
    '''按计划复制文件;返回复制数。运行中的 update.bat 自身除外。'''
    n = 0
    for rel, _ in plan:
        if rel == 'update.bat':
            continue  # 运行中的启动器不在本次覆盖(见 update.bat.new 提示)
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_root / rel, dst)
        n += 1
    return n


def stage_update_bat_new(src_root: Path) -> bool:
    '''zip 里带回了不同的 update.bat:写 update.bat.new 并提示,返回是否有待应用。'''
    new_bat = src_root / 'update.bat'
    cur = ROOT / 'update.bat'
    if not new_bat.is_file():
        return False
    if cur.is_file() and _sha256(new_bat) == _sha256(cur):
        return False
    (ROOT / 'update.bat.new').write_bytes(new_bat.read_bytes())
    print('[update] 注意:本次更新包含启动器 update.bat 自身的变化。')
    print('         已写为 update.bat.new——请在本次更新完成后,手动把 update.bat.new 改名为 update.bat。')
    return True


def zip_mode(*, dry: bool, yes: bool) -> None:
    repo = parse_remote_origin() or DEFAULT_REPO
    tmp = Path(tempfile.mkdtemp(prefix='stf-update-'))
    try:
        zip_path = tmp / 'src.zip'
        download_zip(zip_path, repo, BRANCH)
        print('[update] 解压中...')
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if '..' in Path(name).parts or Path(name).is_absolute():
                    raise UpdateError(f'zip 内含异常路径:{name}')
            zf.extractall(tmp / 'extracted')
        children = [d for d in (tmp / 'extracted').iterdir() if d.is_dir()]
        if len(children) != 1:
            raise UpdateError('zip 解压结果异常:未找到唯一的顶层目录。')
        src_root = children[0]
        plan = plan_zip_updates(src_root)
        if not plan:
            print('[update] 已是最新(所有文件内容一致)。')
        else:
            show_plan(plan, dry=dry)
            if dry:
                return
            if not confirm(plan, yes=yes):
                print('[update] 已取消,未做任何改动。')
                return
            backup_dir = BACKUP_ROOT / time.strftime('%Y%m%d-%H%M%S')
            changed = [r for r, s in plan if s == 'changed']
            n = backup_files(changed, backup_dir, dry=False)
            if n:
                print(f'[update] 已把 {n} 个将被覆盖的文件备份到 {backup_dir.relative_to(ROOT)}/')
            before = snapshot_requirements()
            copied = apply_zip(src_root, plan)
            after = snapshot_requirements()
            stage_update_bat_new(src_root)  # update.bat 自身变化 → update.bat.new + 提示
            print(f'[update] 完成:更新 {copied} 个文件。')
            _post_hints(before, after, [r for r, _ in plan])
        return
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _post_hints(before: dict[str, str], after: dict[str, str], changed_rel: list[str]) -> None:
    for h in requirements_hints(before, after):
        print(f'[update] 提示:{h}')
    if any(r.startswith(STATIC_PREFIX) for r in changed_rel):
        print('[update] 提示:WebUI 静态文件有变化,浏览器请 Ctrl+F5 强制刷新。')


# ---------------------------------------------------------------------------
# git 路径
# ---------------------------------------------------------------------------
def git_mode(*, dry: bool, yes: bool) -> bool:
    '''git 路径;返回 True 表示已处理(含"已最新"),False 表示应回退 zip 路径。'''
    if not git_on_path():
        print('[update] 发现 .git 但 git 命令不可用,回退 zip 方式更新。')
        return False
    r = run_git(['symbolic-ref', '--short', '-q', 'HEAD'])
    if r.returncode != 0:
        print('[update] 无法确定当前分支(游离 HEAD?),回退 zip 方式更新。')
        return False
    branch = r.stdout.strip()
    print(f'[update] git 方式:当前分支 {branch},正在 fetch...')
    r = run_git(['fetch', '--quiet', 'origin'])
    if r.returncode != 0:
        raise UpdateError(
            f'git fetch 失败:{r.stderr.strip() or r.returncode}。'
            f'网络受限时可改用 update.bat --zip 直接下载最新代码。')
    upstream = run_git(['rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}'])
    if upstream.returncode != 0:
        up = f'origin/{branch}'
        if run_git(['rev-parse', '--verify', '--quiet', up]).returncode != 0:
            raise UpdateError(f'当前分支 {branch} 没有远程跟踪分支,无法比较;请手动处理。')
    else:
        up = upstream.stdout.strip()
    behind = int(run_git(['rev-list', '--count', f'HEAD..{up}']).stdout.strip() or 0)
    ahead = int(run_git(['rev-list', '--count', f'{up}..HEAD']).stdout.strip() or 0)
    if behind == 0:
        extra = f'(本地有 {ahead} 个未推送提交)' if ahead else ''
        print(f'[update] 已是最新{extra}。')
        return True
    print(f'[update] 落后远程 {behind} 个提交' + (f',本地领先 {ahead} 个' if ahead else ''))
    if ahead and behind:
        raise UpdateError(
            '本地与远程已分叉(本地有未推送提交),无法快进合并。'
            '请手动 git pull 处理,或用 update.bat --zip 直接覆盖为最新代码。')

    dirty = git_status_paths()
    stashed = False
    backup_dir = BACKUP_ROOT / time.strftime('%Y%m%d-%H%M%S')
    if dirty:
        print(f'[update] 本地有 {len(dirty)} 个未提交改动:')
        for p in dirty[:10]:
            print(f'    {p}')
        if len(dirty) > 10:
            print(f'    ... 其余 {len(dirty) - 10} 个')
        print(f'更新会先备份这些文件到 {backup_dir.relative_to(ROOT)}/ 并 git stash,'
              f'更新完成后可用 git stash pop 恢复(可能需手动解决冲突)。')
        if dry:
            print('[dry-run] 未做任何改动。')
            return True
        if not confirm([(p, 'changed') for p in dirty], yes=yes):
            print('[update] 已取消,未做任何改动。')
            return True
        backup_files(dirty, backup_dir, dry=False)
        r = run_git(['stash', 'push', '--include-untracked',
                     '-m', f'update.bat auto-backup {time.strftime("%Y%m%d-%H%M%S")}'])
        if r.returncode != 0:
            raise UpdateError(f'git stash 失败:{r.stderr.strip() or r.returncode}(未做任何改动)')
        stashed = True

    # update.bat 自身若在本次变更内:pull 会覆盖运行中的启动器,警告但继续
    # (bat 极少变化;cmd 从旧偏移读新文件可能输出错乱,重跑一次 update.bat 即可)
    changed_files = run_git(['diff', '--name-only', 'HEAD', up]).stdout.split()
    if 'update.bat' in changed_files:
        print('[update] 警告:本次更新包含启动器 update.bat 自身的变化,pull 会覆盖它;'
              '更新过程中/之后启动器行为可能异常(无害),完成后请再运行一次 update.bat。')

    before = snapshot_requirements()
    old_head = run_git(['rev-parse', 'HEAD']).stdout.strip()
    r = run_git(['pull', '--ff-only', '--quiet'], timeout=GIT_TIMEOUT * 2)
    if r.returncode != 0:
        if stashed:
            run_git(['stash', 'pop'])  # 回滚:恢复本地改动
        raise UpdateError(
            f'git pull 失败:{r.stderr.strip() or r.returncode}'
            + ('(本地改动已 stash pop 恢复)' if stashed else ''))
    new_head = run_git(['rev-parse', 'HEAD']).stdout.strip()
    after = snapshot_requirements()
    print(f'[update] 完成:已更新到 {new_head[:8]}({behind} 个提交)。')
    if stashed:
        print(f'[update] 本地改动已存入 stash(git stash list 可见 update.bat auto-backup),'
              f'文件级备份在 {backup_dir.relative_to(ROOT)}/;git stash pop 可恢复。')
    diff_files = run_git(['diff', '--name-only', old_head, new_head]).stdout.split()
    _post_hints(before, after, diff_files)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='一键更新项目代码(详见 update.bat 头部注释)')
    ap.add_argument('--yes', action='store_true', help='跳过确认(覆盖前仍备份)')
    ap.add_argument('--dry-run', action='store_true', help='只显示将做什么,不改动')
    ap.add_argument('--zip', action='store_true', help='强制 zip 方式(即使有 git)')
    args = ap.parse_args(argv)

    print('=' * 60)
    print(' See-through Fast - 一键更新')
    if args.dry_run:
        print(' (dry-run: 只打印将做什么,不实际改动)')
    print('=' * 60)
    try:
        done = False
        if not args.zip and is_git_repo():
            done = git_mode(dry=args.dry_run, yes=args.yes)
        if not done:
            zip_mode(dry=args.dry_run, yes=args.yes)
    except UpdateError as e:
        print(f'[update] 错误:{e}', file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired:
        print('[update] 错误:git/下载超时,请检查网络后重试。', file=sys.stderr)
        return 1
    print('=' * 60)
    return 0


if __name__ == '__main__':
    sys.exit(main())
