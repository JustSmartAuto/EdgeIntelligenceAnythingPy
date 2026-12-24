import ctypes, sys
from ctypes import wintypes
sys.path.insert(0, ".")  # 原个人工作路径已脱敏，改为在工程根目录运行
from mtt_egpu import pnp
dll = pnp._setupapi()
guid = pnp.GUID.parse(pnp.GUID_DEVCLASS_DISPLAY)
h = dll.SetupDiGetClassDevsW(ctypes.byref(guid), None, None, 0x02)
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
    dll.SetupDiGetDeviceInstanceIdW(h, ctypes.byref(info), buf, ctypes.sizeof(buf), ctypes.byref(need))
    iid = buf.value
    if "VEN_10DE" not in iid:
        continue
    print("device:", iid)
    for pid in (19, 20, 21):
        pk = pnp.PROPERTYKEY(fmtid=pnp.GUID.parse("{a45c254e-df1c-4efd-8020-67d146a850e0}"), pid=pid)
        size = wintypes.DWORD(0)
        ok = dll.SetupDiGetDevicePropertyW(h, ctypes.byref(info), ctypes.byref(pk), None, 0, ctypes.byref(size), 0)
        print("  pid", pid, "sizequery ok=", ok, "size=", size.value, "err=", ctypes.get_last_error())
        if size.value:
            b = ctypes.create_string_buffer(size.value)
            ok2 = dll.SetupDiGetDevicePropertyW(h, ctypes.byref(info), ctypes.byref(pk), b, ctypes.sizeof(b), ctypes.byref(size), 0)
            print("    get ok=", ok2, "bytes=", size.value, b.raw[:64].hex())
    break
