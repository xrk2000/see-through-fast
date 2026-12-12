"""See-through application package. Importing it does not load GPU or web libraries."""
import os
import platform

# CLIP uses native PyTorch activations. Set these before Transformers/kernels
# import their decorators, including on the WebUI's first dependency probe.
os.environ.setdefault('USE_HUB_KERNELS', '0')
os.environ.setdefault('DISABLE_KERNEL_MAPPING', '1')  # older Transformers delegates to kernels

# Windows WMI fail-fast:本机 WMI 服务会间歇性挂死,numpy.testing 等导入链经
# platform.machine() -> platform._wmi_query 无限阻塞(faulthandler 实测栈顶),
# 曾导致 start.bat 前置门/独立脚本卡死。查询失败时 platform 会回退环境变量,
# machine()/node() 结果不受影响。SEETHROUGH_WMI_GUARD=0 可关闭(诊断 WMI 用)。
if os.name == 'nt' and os.environ.get('SEETHROUGH_WMI_GUARD', '1') != '0' \
        and hasattr(platform, '_wmi_query'):
    def _wmi_query_fail_fast(*_args, **_kwargs):
        raise OSError('WMI disabled by seethrough fail-fast guard')

    platform._wmi_query = _wmi_query_fail_fast

__version__ = '1.2.1'
