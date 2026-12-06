'''pytest 全局配置。

WMI fail-fast:Windows 上 WMI 服务偶发挂死时,``platform._wmi_query`` 会无限
阻塞——numpy.testing 经 platform.machine() 触发该查询,而 psd_tools 保存的
导入链(psd_tools.composite → scipy → numpy.testing)恰好在测试写 PSD 时
首次走到,整个测试进程随之卡死(实测 faulthandler 栈顶为 _wmi_query)。
这里把 WMI 查询替换为立即失败:platform 自身会优雅回退到环境变量,断言
不受影响,只是不再可能无限等待。与 out/ 诊断脚本使用的 workaround 一致。
'''
import platform

if hasattr(platform, '_wmi_query'):
    def _wmi_query_fail_fast(*args, **kwargs):
        raise OSError('WMI disabled in tests')

    platform._wmi_query = _wmi_query_fail_fast