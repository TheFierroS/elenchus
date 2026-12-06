"""The machine's other traces, in each world (M3.1, world.py).

Anti-analysis code does not only ask the CPU and the PEB. It lists the
running processes for a debugger or a VM's tools and checks its own parent,
looks for a debugger's window, opens a VM's registry key, asks whether a
VM's driver file exists, reads the network card's MAC address. Before
this, the world had no processes, no windows, no files and no keys in any
world, so such a check read the same on every machine - not wrong, but
blind.

Each world now has the traces its name implies, and only those:

  clean             a bare-metal Windows desktop: the system's processes,
                    explorer.exe, the program (its child); an Intel network
                    card; no VM key, no VM driver file, no debugger window.
  debugged          the same, and x64dbg (x32dbg for a 32-bit program)
                    running the program: its process, the program's parent.
  slow clock        as clean.
  virtual machine   the same as clean, inside VMware with its Tools: their
                    processes (vmtoolsd.exe, VGAuthService.exe), the key
                    HKLM\\SOFTWARE\\VMware, Inc.\\VMware Tools, the drivers
                    vmmouse.sys and vmhgfs.sys, and a network card with
                    VMware's address prefix 00:0C:29, which VMware's
                    emulated Intel 82574L reports.

What a world cannot say is declined, not guessed: a window asked for by
a class that is not a known other tool's, on a machine with a debugger
open; a key not in the table, or a 32-bit program's view of one, which
WOW64 redirects; a file outside C:\\Windows, or deeper in it than the
listing goes.

Files (M5.1): C:\\Windows as a stock Windows holds it, from the listing
export_names.py --windows takes of a real one (exports/<arch>/files.txt,
Microsoft's files only), as a process of that width sees it - a 32-bit
program's System32 is SysWOW64, Sysnative the real System32, and the
folders WOW64 exempts (drivers\\etc, catroot, spool...) the real ones.
What the listing has is there, what it lacks is not.

Layouts are measured from the Windows SDK headers (MinGW-w64's):
PROCESSENTRY32(W) and IP_ADAPTER_INFO, per pointer width.
"""

from __future__ import annotations

import struct
from functools import cache

from elenchus.emulation import world
from elenchus.emulation.harness import StubDeclined
from elenchus.emulation.winapi import (
    ERROR_FILE_NOT_FOUND,
    ERROR_SUCCESS,
    _ansi,
    _arch,
    _mask,
    _observe,
    _root,
    _set_last_error,
    _wide,
    windows,
)

ERROR_NO_MORE_FILES = 18
ERROR_BUFFER_OVERFLOW = 111
INVALID_FILE_ATTRIBUTES = 0xFFFF_FFFF
FILE_ATTRIBUTE_ARCHIVE = 0x20
FILE_ATTRIBUTE_DIRECTORY = 0x10
ERROR_PATH_NOT_FOUND = 3
TH32CS_SNAPPROCESS = 0x2
HKEY_LOCAL_MACHINE = 0x8000_0002
KEY_WOW64_64KEY = 0x0100

# --- the processes ----------------------------------------------------------------

PROGRAM_ID = world.PROCESS_ID
EXPLORER_ID = world.PARENT_PROCESS_ID
DEBUGGER_ID = 0x0E00

# (id, parent, name), in the order a snapshot lists them.
SYSTEM_PROCESSES = (
    (0, 0, "[System Process]"),
    (4, 0, "System"),
    (0x7C, 4, "Registry"),
    (0x1A4, 4, "smss.exe"),
    (0x234, 0x1EC, "csrss.exe"),
    (0x298, 0x1EC, "wininit.exe"),
    (0x2F4, 0x298, "services.exe"),
    (0x30C, 0x298, "lsass.exe"),
    (0x3A0, 0x2F4, "svchost.exe"),
)
VM_PROCESSES = (
    (0x6C0, 0x2F4, "VGAuthService.exe"),
    (0x700, 0x2F4, "vmtoolsd.exe"),
)


def parent_id(variant: str) -> int:
    """The program's parent: the debugger running it, or explorer."""
    return DEBUGGER_ID if variant == world.DEBUGGED else EXPLORER_ID


def processes(variant: str, bits: int) -> tuple:
    listed = list(SYSTEM_PROCESSES)
    if variant == world.VIRTUAL:
        listed += VM_PROCESSES
    listed.append((EXPLORER_ID, 0x2E0, "explorer.exe"))
    if variant == world.DEBUGGED:
        name = "x64dbg.exe" if bits == 64 else "x32dbg.exe"
        listed.append((DEBUGGER_ID, EXPLORER_ID, name))
    listed.append((PROGRAM_ID, parent_id(variant), "program.exe"))
    return tuple(listed)


# PROCESSENTRY32 / PROCESSENTRY32W: (size A, size W, th32ProcessID,
# th32ParentProcessID, pcPriClassBase, szExeFile), from the SDK headers.
ENTRY_LAYOUT = {64: (304, 568, 8, 32, 36, 44),
                32: (296, 556, 8, 24, 28, 36)}


def _snapshots(m) -> dict:
    return m.arena.state.setdefault("snapshots", {})


SNAPSHOT_HANDLE = 0x0000_0A00


@windows(2)
def create_toolhelp32_snapshot(m) -> None:
    """HANDLE CreateToolhelp32Snapshot(DWORD flags, DWORD pid). The
    process list (TH32CS_SNAPPROCESS) only; threads, modules and heaps are
    declined."""
    flags = m.arg(0) & 0xFFFF_FFFF
    if flags & ~0x8000_0000 != TH32CS_SNAPPROCESS:   # TH32CS_INHERIT aside
        raise StubDeclined(f"a toolhelp snapshot of {flags:#x}")
    snapshots = _snapshots(m)
    handle = SNAPSHOT_HANDLE + 4 * len(snapshots)
    snapshots[handle] = [processes(world.variant_of(m.arena),
                                   _arch(m).bits), 0]
    _observe(m, world.PROCESS_CHECK, "lists the running processes")
    m.set_return(handle)


def _process32(wide: bool, first: bool):
    def stub(m) -> None:
        handle = m.arg(0) & _mask(m)
        snapshot = _snapshots(m).get(handle)
        if snapshot is None:
            raise StubDeclined("a snapshot no stub made")
        entry = m.arg(1) & _mask(m)
        size_a, size_w, pid, parent, priority, exe = \
            ENTRY_LAYOUT[_arch(m).bits]
        size = size_w if wide else size_a
        if int.from_bytes(m.read(entry, 4), "little") != size:
            # A dwSize not set to the structure's size fails on Windows;
            # with what error is not documented.
            raise StubDeclined("PROCESSENTRY32.dwSize is not its size")
        if first:
            snapshot[1] = 0
        listed, at = snapshot
        if at >= len(listed):
            _set_last_error(m, ERROR_NO_MORE_FILES)
            m.set_return(0)
            return
        process_id, parent_of, name = listed[at]
        snapshot[1] = at + 1
        block = bytearray(size)
        block[0:4] = size.to_bytes(4, "little")
        block[pid:pid + 4] = process_id.to_bytes(4, "little")
        block[parent:parent + 4] = parent_of.to_bytes(4, "little")
        block[priority:priority + 4] = (8).to_bytes(4, "little")
        text = name.encode("utf-16-le" if wide else "ascii")
        block[exe:exe + len(text)] = text
        m.write(entry, bytes(block))
        m.set_return(1)
    return stub


def close_snapshot(m, handle: int) -> bool:
    """CloseHandle's part: a snapshot closes (winapi.close_handle)."""
    return _snapshots(m).pop(handle, None) is not None


# --- windows ---------------------------------------------------------------------

# The window classes of debuggers other than x64dbg, as the anti-debugging
# references list them: no world runs one, so none has such a window.
OTHER_TOOLS = {"ollydbg", "windbgframeclass", "id", "zeta debugger",
               "rock debugger", "obsidiangui"}


# VirtualBox's guest tray window, class and title (al-khaser's checks): the
# virtual machine here is VMware's, so no world has it.
VIRTUALBOX_WINDOWS = {"vboxtraytoolwndclass", "vboxtraytoolwnd"}


def debugger_window(bits: int, klass: str | None, title: str | None) -> int:
    """The open debugger's window FindWindow finds, as the kit measured
    x64dbg's (x32dbg's for a 32-bit program): its class and its exact
    title, matched as FindWindow matches them, without regard to case. A
    window handle for it, or 0 if none matches. Its main window's title
    names the program and the language's words, so only its class finds
    it."""
    windows = world.measured().get("debugger_windows", {}).get(str(bits), [])
    for i, (known_class, known_title) in enumerate(windows):
        if klass is not None and klass.lower() != known_class.lower():
            continue
        if title is not None and title.lower() != known_title.lower():
            continue
        if klass is None and title is None:
            continue
        return DEBUGGER_WINDOW + 4 * i
    return 0


DEBUGGER_WINDOW = 0x0001_02A4          # the window handles it is given


def _find_window(wide: bool):
    def stub(m) -> None:
        def text(index):
            address = m.arg(index) & _mask(m)
            if address == 0:
                return None
            if address < 0x10000:
                raise StubDeclined("a window class given as an atom")
            raw = _wide(m, address) if wide else _ansi(m, address)
            return raw.decode("utf-16-le" if wide else "latin-1",
                              "replace")
        klass, title = text(0), text(1)
        _observe(m, world.WINDOW_CHECK,
                 f"looks for a window: class {klass!r}, title {title!r}")
        variant = world.variant_of(m.arena)
        if variant in (world.CLEAN, world.SLOW_CLOCK):
            m.set_return(0)           # a desktop with no other windows
        elif variant == world.DEBUGGED and (found := debugger_window(
                _arch(m).bits, klass, title)):
            m.set_return(found)
        elif klass is not None and klass.lower() in OTHER_TOOLS:
            m.set_return(0)
        elif (klass or "").lower() in VIRTUALBOX_WINDOWS or \
                (title or "").lower() in VIRTUALBOX_WINDOWS:
            m.set_return(0)           # no world is a VirtualBox guest
        else:
            raise StubDeclined(f"which windows a {variant} machine shows")
    return stub


# --- the registry and files ---------------------------------------------------------

VM_KEYS = {"software\\vmware, inc.\\vmware tools"}
VM_KEY_HANDLE = 0x0000_02A0


def _normal(path: str) -> str:
    return path.replace("/", "\\").strip().lower()


def _reg_open(wide: bool):
    def stub(m) -> None:
        """RegOpenKeyEx: the VM's key on a virtual machine, under
        HKEY_LOCAL_MACHINE; any other key under a root, as before, does
        not exist."""
        if not _root(m, 0):
            raise StubDeclined("a registry key no stub opened")
        address = m.arg(1) & _mask(m)
        name = ""
        if address:
            raw = _wide(m, address) if wide else _ansi(m, address)
            name = raw.decode("utf-16-le" if wide else "latin-1", "replace")
        key = _normal(name)
        if (m.arg(0) & 0xFFFF_FFFF) == HKEY_LOCAL_MACHINE and key in VM_KEYS:
            _observe(m, world.REGISTRY_CHECK, f"opens HKLM\\{name}")
            if _arch(m).bits == 32 and not m.arg(3) & KEY_WOW64_64KEY:
                raise StubDeclined("a 32-bit view of the key, which WOW64 "
                                   "redirects")
            if world.variant_of(m.arena) == world.VIRTUAL:
                out = m.arg(4) & _mask(m)
                m.write(out, VM_KEY_HANDLE.to_bytes(_arch(m).word, "little"))
                m.set_return(ERROR_SUCCESS)
                return
        m.set_return(ERROR_FILE_NOT_FOUND)
    return stub


def opened_key(handle: int) -> bool:
    return handle == VM_KEY_HANDLE


# --- what is on disk (M5.1) -------------------------------------------------------

WINDOWS = "c:\\windows\\"
# Under System32, what WOW64 does not redirect for a 32-bit program.
NOT_REDIRECTED = ("catroot\\", "catroot2\\", "driverstore\\",
                  "drivers\\etc\\", "logfiles\\", "spool\\")
# The VM's files, in the real System32 (a 32-bit program's System32 view
# is SysWOW64, where they are not).
VM_SYSTEM_FILES = {"system32\\drivers\\vmmouse.sys",
                   "system32\\drivers\\vmhgfs.sys"}
FILE, DIRECTORY, ABSENT, NO_PATH = "file", "directory", "absent", "no path"


@cache
def _listing(bits: int) -> frozenset | None:
    """C:\\Windows's entries as a process of that width sees it, relative
    and lowercased, directories with a trailing backslash; None if the
    listing is not here."""
    from elenchus.emulation.modules import EXPORTS_DIR
    path = EXPORTS_DIR / ("x64" if bits == 64 else "x86") / "files.txt"
    try:
        text = path.read_text()
    except OSError:
        return None
    return frozenset(line.strip() for line in text.splitlines()
                     if line.strip() and not line.startswith("#"))


def on_disk(bits: int, path: str, variant: str = world.CLEAN) -> str | None:
    """FILE, DIRECTORY, ABSENT or NO_PATH (a folder on the way is missing)
    for `path` as a process of that width finds it, or None if not known
    here: outside C:\\Windows, deeper than the listing, or no listing."""
    p = _normal(path)
    for prefix in ("\\\\?\\", "\\??\\"):
        p = p.removeprefix(prefix)
    if not p.startswith(WINDOWS):
        return None
    rest = p[len(WINDOWS):]
    view = bits
    top, _, inner = rest.partition("\\")
    if top == "system32" and bits == 32 and any(
            (inner + "\\").startswith(e) for e in NOT_REDIRECTED):
        view = 64
    elif top == "syswow64":
        view, rest = 32, "system32\\" + inner
    elif top == "sysnative":
        if bits == 64:
            return NO_PATH if inner else ABSENT
        view, rest = 64, "system32\\" + inner
    rest = rest.rstrip("\\")
    if not rest:
        return DIRECTORY
    if view == 64 and rest in VM_SYSTEM_FILES:
        # A VM's drivers: on a virtual machine only (M3.1).
        return FILE if variant == world.VIRTUAL else ABSENT
    listing = _listing(view)
    if listing is None:
        return None
    if rest in listing:
        return FILE
    if rest + "\\" in listing:
        return DIRECTORY
    folder = rest.rpartition("\\")[0]
    exists = not folder or folder + "\\" in listing
    if _listed_inside(folder):
        # The listing holds this folder's contents: not in it, not there.
        return ABSENT if exists else NO_PATH
    if exists:
        return None                     # a folder the listing does not open
    parent = folder.rpartition("\\")[0]
    return NO_PATH if _listed_inside(parent) else None


def _listed_inside(folder: str) -> bool:
    """Whether the listing holds `folder`'s contents, not just its name."""
    return folder in ("", "system", "system32") or folder.startswith(
        "system32\\") and folder[len("system32\\"):] in LISTED_FOLDERS


# The system folder's subfolders the listing opens (export_names.py).
LISTED_FOLDERS = ("drivers", "wbem", "windowspowershell\\v1.0", "openssh")


def _get_file_attributes(wide: bool):
    def stub(m) -> None:
        """DWORD GetFileAttributes(path). Under C:\\Windows, as the
        listing has it (on_disk): a file is archive, a folder a directory;
        a missing one INVALID_FILE_ATTRIBUTES and ERROR_FILE_NOT_FOUND, or
        ERROR_PATH_NOT_FOUND when a folder on the way is missing. A VM's
        drivers are there on a virtual machine. Anything else is not known
        here."""
        address = m.arg(0) & _mask(m)
        raw = _wide(m, address) if wide else _ansi(m, address)
        path = raw.decode("utf-16-le" if wide else "latin-1", "replace")
        found = on_disk(_arch(m).bits, path, world.variant_of(m.arena))
        if found is None:
            raise StubDeclined(f"whether {path!r} exists is not known here")
        _observe(m, world.FILE_CHECK, f"asks whether {path} exists")
        if found == FILE:
            m.set_return(FILE_ATTRIBUTE_ARCHIVE)
        elif found == DIRECTORY:
            m.set_return(FILE_ATTRIBUTE_DIRECTORY)
        else:
            _set_last_error(m, ERROR_FILE_NOT_FOUND if found == ABSENT
                            else ERROR_PATH_NOT_FOUND)
            m.set_return(INVALID_FILE_ATTRIBUTES)
    return stub


def library_on_disk(bits: int, name: str) -> str | None:
    """Whether LoadLibrary would find DLL `name` on disk - FILE or ABSENT -
    or None if not known. A bare name is looked for where Windows looks:
    the program's folder (the program alone, in this world), the system
    folder, the 16-bit one, C:\\Windows, and the folders on a fresh
    account's PATH; a path, where it says."""
    name = name.replace("/", "\\")
    if "\\" in name:
        found = on_disk(bits, name)
        return None if found is None else (FILE if found == FILE else ABSENT)
    if _listing(bits) is None:
        return None
    for folder in ("system32", "system", "", "system32\\wbem",
                   "system32\\windowspowershell\\v1.0", "system32\\openssh"):
        found = on_disk(bits, WINDOWS + (folder + "\\" if folder else "") + name)
        if found is None:
            return None
        if found == FILE:
            return FILE
    return ABSENT


# --- the network card ----------------------------------------------------------------

# IP_ADAPTER_INFO, from the SDK header: size, IP_ADDR_STRING's size, and the
# offsets of Description, AddressLength, Address, Index, Type, DhcpEnabled,
# IpAddressList, GatewayList, DhcpServer.
ADAPTER_LAYOUT = {64: (704, 48, 272, 404, 408, 416, 420, 424, 440, 488, 536),
                  32: (640, 40, 268, 400, 404, 412, 416, 420, 428, 468, 508)}
ADAPTER_NAME = "{2B3C4D5E-6F70-4182-93A4-B5C6D7E8F901}"
CLEAN_CARD = ("Intel(R) Ethernet Connection (7) I219-V",
              bytes.fromhex("001B2154A3C7"))
VM_CARD = ("Intel(R) 82574L Gigabit Network Connection",
           bytes.fromhex("000C295A1B7E"))
MIB_IF_TYPE_ETHERNET = 6


def card(variant: str) -> tuple:
    return VM_CARD if variant == world.VIRTUAL else CLEAN_CARD


@windows(2)
def get_adapters_info(m) -> None:
    """ULONG GetAdaptersInfo(PIP_ADAPTER_INFO info, PULONG size). One
    Ethernet card; a buffer too small gets the size and
    ERROR_BUFFER_OVERFLOW, as documented."""
    bits = _arch(m).bits
    (size, _, description, length, address, index, kind, dhcp,
     ip_list, gateway, server) = ADAPTER_LAYOUT[bits]
    _observe(m, world.ADAPTER_CHECK, "reads the network card")
    out, size_at = m.arg(0) & _mask(m), m.arg(1) & _mask(m)
    if size_at == 0:
        m.set_return(87)                              # ERROR_INVALID_PARAMETER
        return
    given = int.from_bytes(m.read(size_at, 4), "little")
    if out == 0 or given < size:
        m.write(size_at, size.to_bytes(4, "little"))
        m.set_return(ERROR_BUFFER_OVERFLOW)
        return
    name, mac = card(world.variant_of(m.arena))
    block = bytearray(size)
    w = 8 if bits == 64 else 4
    block[w:w + 4] = (1).to_bytes(4, "little")                       # ComboIndex
    block[w + 4:w + 4 + len(ADAPTER_NAME)] = ADAPTER_NAME.encode()
    block[description:description + len(name)] = name.encode()
    block[length:length + 4] = (6).to_bytes(4, "little")
    block[address:address + 6] = mac
    block[index:index + 4] = (1).to_bytes(4, "little")
    block[kind:kind + 4] = MIB_IF_TYPE_ETHERNET.to_bytes(4, "little")
    block[dhcp:dhcp + 4] = (1).to_bytes(4, "little")
    for at, ip, mask in ((ip_list, "192.168.1.23", "255.255.255.0"),
                         (gateway, "192.168.1.1", "0.0.0.0"),
                         (server, "192.168.1.1", "255.255.255.255")):
        block[at + w:at + w + len(ip)] = ip.encode()
        block[at + w + 16:at + w + 16 + len(mask)] = mask.encode()
    m.write(out, bytes(block))
    m.set_return(ERROR_SUCCESS)


# --- GetAdaptersAddresses (M5.3) -------------------------------------------------
#
# IP_ADAPTER_ADDRESSES and the lists it points to, measured from MinGW-w64's
# iptypes.h (offsetof, sizeof) per width. The machine's network, as
# GetAdaptersInfo has it: the Ethernet card (192.168.1.23/24, router and
# DNS at 192.168.1.1) and, as Windows lists it here too, the loopback
# pseudo-interface (127.0.0.1/8). IPv6 is off on both: no IPv6 address,
# Ipv6IfIndex 0 - the world's choice, so no address is made up for it.

ADDRESSES_LAYOUT = {
    64: dict(size=448, next=8, name=16, unicast=24, anycast=32, multicast=40,
             dns=48, suffix=56, description=64, friendly=72, mac=80,
             mac_length=88, flags=92, mtu=96, kind=100, status=104,
             prefix=176, transmit=184, receive=192, gateway=208),
    32: dict(size=376, next=8, name=12, unicast=16, anycast=20, multicast=24,
             dns=28, suffix=32, description=36, friendly=40, mac=44,
             mac_length=52, flags=56, mtu=60, kind=64, status=68,
             prefix=140, transmit=144, receive=152, gateway=164),
}
# Each list entry: (size, the SOCKET_ADDRESS's offset); a unicast entry
# also OnLinkPrefixLength's and PrefixOrigin's (then SuffixOrigin, DadState,
# ValidLifetime, PreferredLifetime, LeaseLifetime, 4 bytes each), a prefix
# entry PrefixLength's.
UNICAST = {64: (64, 16, 56, 32), 32: (48, 12, 44, 20)}
PREFIX = {64: (40, 16, 32), 32: (24, 12, 20)}
LISTED = {64: (32, 16), 32: (24, 12)}        # multicast, DNS, gateway
SOCKADDR_IN = 16
AF_INET, AF_UNSPEC, AF_INET6 = 2, 0, 23
GAA_FLAG_SKIP_UNICAST, GAA_FLAG_SKIP_ANYCAST = 0x1, 0x2
GAA_FLAG_SKIP_MULTICAST, GAA_FLAG_SKIP_DNS_SERVER = 0x4, 0x8
GAA_FLAG_INCLUDE_PREFIX, GAA_FLAG_SKIP_FRIENDLY_NAME = 0x10, 0x20
GAA_FLAG_INCLUDE_GATEWAYS = 0x80
GAA_KNOWN = 0xFF
IF_TYPE_SOFTWARE_LOOPBACK = 24
IP_ADAPTER_DHCP_ENABLED, IP_ADAPTER_IPV4_ENABLED = 0x4, 0x80
LOOPBACK_NAME = "{6A1B2C3D-4E5F-4061-8293-A4B5C6D7E8F9}"


def _adapters(variant: str) -> list:
    """The machine's interfaces, in the order Windows lists them."""
    name, mac = card(variant)
    return [
        dict(name=ADAPTER_NAME, index=7, description=name, friendly="Ethernet",
             mac=mac, flags=IP_ADAPTER_DHCP_ENABLED | IP_ADAPTER_IPV4_ENABLED,
             mtu=1500, kind=MIB_IF_TYPE_ETHERNET, speed=1_000_000_000,
             address=(192, 168, 1, 23), length=24,
             prefixes=[((192, 168, 1, 0), 24), ((192, 168, 1, 23), 32),
                       ((192, 168, 1, 255), 32), ((224, 0, 0, 0), 4),
                       ((255, 255, 255, 255), 32)],
             multicast=[(224, 0, 0, 1)], dns=[(192, 168, 1, 1)],
             gateway=[(192, 168, 1, 1)],
             origin=3, lease=86_400),           # by DHCP, leased for a day
        dict(name=LOOPBACK_NAME, index=1,
             description="Software Loopback Interface 1",
             friendly="Loopback Pseudo-Interface 1", mac=b"",
             flags=IP_ADAPTER_IPV4_ENABLED, mtu=0xFFFF_FFFF,
             kind=IF_TYPE_SOFTWARE_LOOPBACK, speed=1_073_741_824,
             address=(127, 0, 0, 1), length=8,
             prefixes=[((127, 0, 0, 0), 8), ((127, 0, 0, 1), 32),
                       ((127, 255, 255, 255), 32), ((224, 0, 0, 0), 4),
                       ((255, 255, 255, 255), 32)],
             multicast=[(224, 0, 0, 1)], dns=[], gateway=[],
             origin=2, lease=0xFFFF_FFFF),      # well known, for ever
    ]


def addresses_block(bits: int, base: int, variant: str, flags: int) -> bytes:
    """The adapters' structures and everything they point to, laid out
    from `base` as one block - GetAdaptersAddresses's buffer."""
    w = 8 if bits == 64 else 4
    a = ADDRESSES_LAYOUT[bits]
    block = bytearray()

    def take(size):
        at = (len(block) + 7) & ~7
        block.extend(bytes(at + size - len(block)))
        return at

    def put(at, value, size=None):
        size = size or w
        block[at:at + size] = (value & ((1 << 8 * size) - 1)).to_bytes(
            size, "little")

    def text(value, wide):
        data = value.encode("utf-16-le" if wide else "latin-1") + bytes(
            2 if wide else 1)
        at = take(len(data))
        block[at:at + len(data)] = data
        return base + at

    def sockaddr(address):
        at = take(SOCKADDR_IN)
        put(at, AF_INET, 2)
        block[at + 4:at + 8] = bytes(address)
        return base + at

    def chain(items, layout, fill=None):
        """A linked list: [(address, extra)], returns the first's address."""
        first, previous = 0, None
        for address, extra in items:
            size, socket = layout[:2]
            at = take(size)
            put(at, size, 4)                              # Length
            put(at + socket, sockaddr(address))
            put(at + socket + w, SOCKADDR_IN, 4)
            if fill is not None:
                fill(at, extra)
            if previous is None:
                first = base + at
            else:
                put(previous + 8, base + at)              # Next
            previous = at
        return first

    adapters = _adapters(variant)
    heads = [take(a["size"]) for _ in adapters]
    for i, (at, adapter) in enumerate(zip(heads, adapters)):
        put(at, a["size"], 4)                             # Length
        put(at + 4, adapter["index"], 4)                  # IfIndex
        if i + 1 < len(heads):
            put(at + a["next"], base + heads[i + 1])
        put(at + a["name"], text(adapter["name"], False))
        if not flags & GAA_FLAG_SKIP_UNICAST:
            def unicast(entry, length, adapter=adapter):
                u = UNICAST[bits]
                origin, lease = adapter["origin"], adapter["lease"]
                put(entry + u[3], origin, 4)              # PrefixOrigin
                put(entry + u[3] + 4, origin, 4)          # SuffixOrigin
                put(entry + u[3] + 8, 4, 4)               # DadState: preferred
                for i in (12, 16, 20):                    # the lifetimes
                    put(entry + u[3] + i, lease, 4)
                put(entry + u[2], length, 1)              # OnLinkPrefixLength
            put(at + a["unicast"], chain(
                [(adapter["address"], adapter["length"])], UNICAST[bits],
                unicast))
        if not flags & GAA_FLAG_SKIP_MULTICAST:
            put(at + a["multicast"], chain(
                [(x, None) for x in adapter["multicast"]], LISTED[bits]))
        if not flags & GAA_FLAG_SKIP_DNS_SERVER:
            put(at + a["dns"], chain([(x, None) for x in adapter["dns"]],
                                     LISTED[bits]))
        put(at + a["suffix"], text("", True))
        put(at + a["description"], text(adapter["description"], True))
        put(at + a["friendly"], text(
            "" if flags & GAA_FLAG_SKIP_FRIENDLY_NAME else adapter["friendly"],
            True))
        block[at + a["mac"]:at + a["mac"] + len(adapter["mac"])] = adapter["mac"]
        put(at + a["mac_length"], len(adapter["mac"]), 4)
        put(at + a["flags"], adapter["flags"], 4)
        put(at + a["mtu"], adapter["mtu"], 4)
        put(at + a["kind"], adapter["kind"], 4)
        put(at + a["status"], 1, 4)                       # IfOperStatusUp
        put(at + a["transmit"], adapter["speed"], 8)
        put(at + a["receive"], adapter["speed"], 8)
        if flags & GAA_FLAG_INCLUDE_PREFIX:
            def prefix(entry, length):
                put(entry + PREFIX[bits][2], length, 4)
            put(at + a["prefix"], chain(adapter["prefixes"], PREFIX[bits],
                                        prefix))
        if flags & GAA_FLAG_INCLUDE_GATEWAYS:
            put(at + a["gateway"], chain(
                [(x, None) for x in adapter["gateway"]], LISTED[bits]))
    return bytes(block)


@windows(5)
def get_adapters_addresses(m) -> None:
    """ULONG GetAdaptersAddresses(ULONG family, ULONG flags, PVOID,
    PIP_ADAPTER_ADDRESSES, PULONG size). The machine's interfaces
    (_adapters) with what `flags` asks for; IPv4 only, so AF_INET6 finds
    none (ERROR_NO_DATA). A buffer too small gets the size and
    ERROR_BUFFER_OVERFLOW, as documented. Flags past the documented
    eight are declined."""
    family, flags = m.arg(0) & 0xFFFF_FFFF, m.arg(1) & 0xFFFF_FFFF
    out, size_at = m.arg(3) & _mask(m), m.arg(4) & _mask(m)
    _observe(m, world.ADAPTER_CHECK, "reads the network adapters")
    if family not in (AF_UNSPEC, AF_INET, AF_INET6) or not size_at:
        m.set_return(87)                              # ERROR_INVALID_PARAMETER
        return
    if flags & ~GAA_KNOWN:
        raise StubDeclined(f"GetAdaptersAddresses flags {flags:#x}")
    if family == AF_INET6:
        m.set_return(232)                             # ERROR_NO_DATA
        return
    bits, variant = _arch(m).bits, world.variant_of(m.arena)
    need = len(addresses_block(bits, 0, variant, flags))
    given = int.from_bytes(m.read(size_at, 4), "little")
    if not out or given < need:
        m.write(size_at, need.to_bytes(4, "little"))
        m.set_return(ERROR_BUFFER_OVERFLOW)
        return
    m.write(out, addresses_block(bits, out, variant, flags))
    m.set_return(ERROR_SUCCESS)


SYSTEM = {
    "GetAdaptersAddresses": get_adapters_addresses,
    "CreateToolhelp32Snapshot": create_toolhelp32_snapshot,
    "Process32First": windows(2)(_process32(False, True)),
    "Process32FirstW": windows(2)(_process32(True, True)),
    "Process32Next": windows(2)(_process32(False, False)),
    "Process32NextW": windows(2)(_process32(True, False)),
    "FindWindowA": windows(2)(_find_window(False)),
    "FindWindowW": windows(2)(_find_window(True)),
    "RegOpenKeyExA": windows(5)(_reg_open(False)),
    "RegOpenKeyExW": windows(5)(_reg_open(True)),
    "GetFileAttributesA": windows(1)(_get_file_attributes(False)),
    "GetFileAttributesW": windows(1)(_get_file_attributes(True)),
    "GetAdaptersInfo": get_adapters_info,
}


# --- exception handlers (M5, exceptions.py) ------------------------------------------

def _dispatcher(m):
    raising = m.arena.state.get("exceptions")
    if raising is None:
        raise StubDeclined("no exception dispatcher in this run")
    return raising


@windows(2)
def add_vectored_exception_handler(m) -> None:
    """PVOID AddVectoredExceptionHandler(ULONG first, handler). The handle
    returned is opaque to the program; here it is the handler's address."""
    handler = m.arg(1) & _mask(m)
    _dispatcher(m).add_vectored(handler, bool(m.arg(0) & 0xFFFF_FFFF))
    _observe(m, world.EXCEPTION, "adds a vectored exception handler")
    m.set_return(handler)


@windows(1)
def remove_vectored_exception_handler(m) -> None:
    """ULONG RemoveVectoredExceptionHandler(PVOID handle). Nonzero when it
    was registered."""
    m.set_return(1 if _dispatcher(m).remove_vectored(m.arg(0) & _mask(m))
                 else 0)


@windows(1)
def set_unhandled_exception_filter(m) -> None:
    """LPTOP_LEVEL_EXCEPTION_FILTER SetUnhandledExceptionFilter(filter). The
    previous filter, none at first."""
    raising = _dispatcher(m)
    previous, raising.filter = raising.filter, m.arg(0) & _mask(m)
    _observe(m, world.EXCEPTION, "sets an unhandled-exception filter")
    m.set_return(previous)


@windows(4)
def raise_exception(m) -> None:
    """void RaiseException(DWORD code, DWORD flags, DWORD count, const
    ULONG_PTR *arguments). Raised to the run's handlers; a handler that
    continues returns from the call."""
    from elenchus.emulation.harness import RaiseRequested
    arch = _arch(m)
    code, flags = m.arg(0) & 0xFFFF_FFFF, m.arg(1) & 0xFFFF_FFFF
    count, source = m.arg(2) & 0xFFFF_FFFF, m.arg(3) & _mask(m)
    if count > 15:
        raise StubDeclined("RaiseException with more than 15 arguments")
    parameters = tuple(int.from_bytes(m.read(source + arch.word * i,
                                             arch.word), "little")
                       for i in range(count)) if source else ()
    site = m.call_site
    sp = m.stack_pointer
    ret = int.from_bytes(m.read(sp, arch.word), "little")
    # Continuing returns from RaiseException: past its return address, and
    # on x86 past the four arguments it pops itself.
    after = sp + arch.word + (16 if arch.bits == 32 else 0)
    raise RaiseRequested(code, site, ret, parameters,
                         flags & 0x1, after)


# --- the thread's context, and unwinding (M5.2) ----------------------------------

CONTEXT_DEBUG_REGISTERS = 0x10
CONTEXT_ARCH = {64: 0x10_0000, 32: 0x1_0000}     # CONTEXT_AMD64, CONTEXT_i386


def _this_thread_context(m, function: str) -> int:
    """The CONTEXT argument of a Get/SetThreadContext on this thread asking
    for the debug registers alone - what anti-debugging code and
    hardware-breakpoint hooks ask for - or a decline. Another thread, or
    other registers - which for the running thread are whatever they
    were inside the call - are not modelled."""
    arch = _arch(m)
    if m.arg(0) & _mask(m) != _mask(m) - 1:
        raise StubDeclined(f"{function} of another thread")
    context = m.arg(1) & _mask(m)
    if not context:
        raise StubDeclined(f"{function} without a context")
    from elenchus.emulation.exceptions import CONTEXT
    flags = int.from_bytes(m.read(context + CONTEXT[arch.bits]["flags"], 4),
                           "little")
    if flags & ~CONTEXT_ARCH[arch.bits] != CONTEXT_DEBUG_REGISTERS:
        raise StubDeclined(f"{function} of registers other than the debug "
                           f"registers (flags {flags:#x})")
    return context


def _debug_registers(m, context: int) -> list:
    from elenchus.emulation.exceptions import CONTEXT
    arch = _arch(m)
    at = context + CONTEXT[arch.bits]["dr0"]
    return [int.from_bytes(m.read(at + arch.word * i, arch.word), "little")
            for i in range(6)]


def _get_context(m) -> None:
    context = _this_thread_context(m, "GetThreadContext")
    raising = _dispatcher(m)
    arch = _arch(m)
    from elenchus.emulation.exceptions import CONTEXT
    at = context + CONTEXT[arch.bits]["dr0"]
    for i, value in enumerate(raising.dr + [raising.dr6, raising.dr7_read()]):
        m.write(at + arch.word * i, value.to_bytes(arch.word, "little"))
    _observe(m, world.DEBUGGER, "reads its debug registers (Dr0-Dr7)")


def _set_context(m) -> None:
    from elenchus.emulation.exceptions import Declined
    context = _this_thread_context(m, "SetThreadContext")
    values = _debug_registers(m, context)
    raising = _dispatcher(m)
    try:
        raising.set_debug(m._uc, values[:4], values[5])
    except Declined as reason:
        raise StubDeclined(str(reason))
    raising.dr6 = values[4] | 0xFFFF_0FF0
    _observe(m, world.EXCEPTION, "sets hardware breakpoints (Dr0-Dr7)")


@windows(2)
def get_thread_context(m) -> None:
    """BOOL GetThreadContext(HANDLE thread, CONTEXT *). This thread's
    Dr0-Dr3, Dr6, Dr7: none set unless the program set them - no world
    here has an analyst's hardware breakpoints."""
    _get_context(m)
    m.set_return(1)


@windows(2)
def set_thread_context(m) -> None:
    """BOOL SetThreadContext(HANDLE thread, const CONTEXT *). This
    thread's debug registers: hardware breakpoints that fire as the
    processor's do (exceptions.Dispatcher.set_debug)."""
    _set_context(m)
    m.set_return(1)


@windows(2)
def nt_get_context_thread(m) -> None:
    """NTSTATUS NtGetContextThread(HANDLE, CONTEXT *): GetThreadContext's."""
    _get_context(m)
    m.set_return(0)


@windows(2)
def nt_set_context_thread(m) -> None:
    """NTSTATUS NtSetContextThread(HANDLE, const CONTEXT *)."""
    _set_context(m)
    m.set_return(0)


@windows(4)
def rtl_unwind(m) -> None:
    """void RtlUnwind(TargetFrame, TargetIp, ExceptionRecord, ReturnValue),
    x86: the SEH frames above the target called to unwind and unlinked,
    then back to the caller (exceptions.Dispatcher.unwind_seh). On x64 it
    is RtlUnwindEx's work, not modelled."""
    from elenchus.emulation.harness import RaiseRequested
    arch = _arch(m)
    if arch.bits == 64:
        raise StubDeclined("RtlUnwind on x64 (RtlUnwindEx's unwind)")
    sp = m.stack_pointer
    ret = int.from_bytes(m.read(sp, 4), "little")
    raise RaiseRequested("unwind", m.arg(0) & _mask(m), m.arg(1) & _mask(m),
                         m.arg(2) & _mask(m), m.arg(3) & _mask(m), ret,
                         sp + 4 + 16)


X64_SEGMENT_CS, X64_SEGMENT_SS = 0x33, 0x2B      # x64 user mode's selectors


@windows(1)
def rtl_capture_context(m) -> None:
    """void RtlCaptureContext(CONTEXT *), x64: the caller's registers as
    they are at the call - rip its return address, rsp past it - with
    ContextFlags saying control and integer registers only (the floating
    point state is not captured here)."""
    from elenchus.emulation.exceptions import CONTEXT
    from elenchus.emulation.unwind import REGISTERS
    arch = _arch(m)
    if arch.bits != 64:
        raise StubDeclined("RtlCaptureContext on 32-bit is not modelled")
    context = m.arg(0) & _mask(m)
    layout = CONTEXT[64]
    regs = _dispatcher(m).regs
    uc = m._uc
    sp = m.stack_pointer
    m.write(context + layout["flags"], (0x10_0003).to_bytes(4, "little"))
    for name in REGISTERS:
        m.write(context + layout[name], uc.reg_read(regs[name]).to_bytes(
            8, "little"))
    m.write(context + layout["rsp"], (sp + 8).to_bytes(8, "little"))
    m.write(context + layout["rip"], m.read(sp, 8))
    m.write(context + layout["eflags"],
            (uc.reg_read(regs["eflags"]) & 0xFFFF_FFFF).to_bytes(4, "little"))
    m.write(context + 0x38, X64_SEGMENT_CS.to_bytes(2, "little"))
    m.write(context + 0x42, X64_SEGMENT_SS.to_bytes(2, "little"))


def _read_of(m):
    return lambda address, size: bytes(m._uc.mem_read(address, size))


@windows(3)
def rtl_lookup_function_entry(m) -> None:
    """PRUNTIME_FUNCTION RtlLookupFunctionEntry(DWORD64 pc, PDWORD64
    image_base, history), x64: the program's .pdata entry for pc, and
    the image's base; NULL where no image holds it. An address in a
    system DLL - whose tables are not modelled - is declined."""
    from elenchus.emulation import modules, unwind
    arch = _arch(m)
    if arch.bits != 64:
        raise StubDeclined("RtlLookupFunctionEntry on 32-bit")
    pc = m.arg(0) & _mask(m)
    if modules.module_at(arch, pc) is not None:
        raise StubDeclined("a function table of a system DLL")
    raising = _dispatcher(m)
    found = unwind.lookup(_read_of(m), raising.images, pc, raising.pdata)
    if found is None or found[1] is None:
        m.set_return(0)
        return
    base_out = m.arg(1) & _mask(m)
    if base_out:
        m.write(base_out, found[0].to_bytes(8, "little"))
    m.set_return(found[1][3])


@windows(8)
def rtl_virtual_unwind(m) -> None:
    """PEXCEPTION_ROUTINE RtlVirtualUnwind(type, image_base, pc, function,
    CONTEXT *, PVOID *handler_data, PDWORD64 establisher, pointers), x64:
    one frame undone in the context (unwind.virtual_unwind); the handler
    if it has one of `type`. The nonvolatile-register pointers are not
    modelled: asked for, declined."""
    from elenchus.emulation import unwind
    from elenchus.emulation.exceptions import CONTEXT
    arch = _arch(m)
    if arch.bits != 64:
        raise StubDeclined("RtlVirtualUnwind on 32-bit")
    kind, base, pc = (m.arg(0) & 0xFFFF_FFFF, m.arg(1) & _mask(m),
                      m.arg(2) & _mask(m))
    entry, context = m.arg(3) & _mask(m), m.arg(4) & _mask(m)
    data_out, frame_out = m.arg(5) & _mask(m), m.arg(6) & _mask(m)
    if m.arg(7) & _mask(m):
        raise StubDeclined("RtlVirtualUnwind's context pointers")
    if not entry or not context:
        raise StubDeclined("RtlVirtualUnwind without a function or context")
    layout = CONTEXT[64]
    ctx = {name: int.from_bytes(m.read(context + layout[name], 8), "little")
           for name in unwind.REGISTERS}
    ctx["rip"] = pc
    function = struct.unpack("<III", m.read(entry, 12)) + (entry,)
    try:
        handler, data, establisher, _ = unwind.virtual_unwind(
            _read_of(m), base, function, ctx, kind)
    except unwind.Unwindable as reason:
        raise StubDeclined(str(reason))
    except Exception as error:                   # noqa: BLE001 - unmapped
        raise StubDeclined(f"unwind data that cannot be read: {error}")
    for name in unwind.REGISTERS + ("rip",):
        m.write(context + layout[name], ctx[name].to_bytes(8, "little"))
    if data_out:
        m.write(data_out, (data or 0).to_bytes(8, "little"))
    if frame_out:
        m.write(frame_out, establisher.to_bytes(8, "little"))
    m.set_return(handler or 0)


SYSTEM.update({
    "GetThreadContext": get_thread_context,
    "SetThreadContext": set_thread_context,
    "NtGetContextThread": nt_get_context_thread,
    "ZwGetContextThread": nt_get_context_thread,
    "NtSetContextThread": nt_set_context_thread,
    "ZwSetContextThread": nt_set_context_thread,
    "RtlUnwind": rtl_unwind,
    "RtlCaptureContext": rtl_capture_context,
    "RtlLookupFunctionEntry": rtl_lookup_function_entry,
    "RtlVirtualUnwind": rtl_virtual_unwind,
})

SYSTEM.update({
    "AddVectoredExceptionHandler": add_vectored_exception_handler,
    "RemoveVectoredExceptionHandler": remove_vectored_exception_handler,
    "SetUnhandledExceptionFilter": set_unhandled_exception_filter,
    "RaiseException": raise_exception,
})
