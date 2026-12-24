import ctypes, sys
from ctypes import wintypes
sys.path.insert(0, ".")  # 原个人工作路径已脱敏，改为在工程根目录运行
from mtt_egpu import pnp
dll = pnp._setupapi()
for label, guid, flags in [
    ("NULL+PRESENT|ALL", pnp.GUID(), 0x102),
    ("NULL+PRESENT", pnp.GUID(), 0x02),
    ("NULL+ALL", pnp.GUID(), 0x100),
    ("PCIcls", pnp.GUID.parse(pnp.GUID_DEVCLASS_PCI), 0x02),
]:
    h = dll.SetupDiGetClassDevsW(ctypes.byref(guid), None, None, flags)
    n = 0
    samples = []
    if h != pnp.INVALID_HANDLE_VALUE:
        idx = 0
        while True:
            info = pnp.SP_DEVINFO_DATA()
            info.cbSize = ctypes.sizeof(pnp.SP_DEVINFO_DATA)
            if not dll.SetupDiEnumDeviceInfo(h, idx, ctypes.byref(info)):
                break
            idx += 1
            need = wintypes.DWORD(0)
            dll.SetupDiGetDeviceInstanceIdW(h, ctypes.byref(info), None, 0, ctypes.byref(need))
            buf = ctypes.create_unicode_buffer(need.value + 1)
            if dll.SetupDiGetDeviceInstanceIdW(h, ctypes.byref(info), buf, ctypes.sizeof(buf), ctypes.byref(need)):
                n += 1
                if len(samples) < 4:
                    samples.append(buf.value)
        dll.SetupDiDestroyDeviceInfoList(h)
    print(label, "count=", n, samples)
