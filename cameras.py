r"""Which OpenCV index is which camera, found by the USB port it is plugged into.

OpenCV numbers cameras in whatever order Windows enumerates them, and that
order changes (in ../so101, index 0 was one webcam on 25 Sep and the other on
30 Sep, and a recorded dataset got the two views swapped). The index is not an
identity.

What does not change is the port each is plugged into, which Windows reports as
the device's LocationInfo. The device path is not enough on its own: both
Lenovo webcams report the serial number SN0001, so which one gets the
serial-based instance id depends on which enumerates first.

So: list DirectShow's video devices in order (that order *is* OpenCV's
CAP_DSHOW index), look up each one's USB location, and match it to CAMERA_PORTS.
If a camera is moved to another port this refuses and says what it found; run
``python cameras.py`` to see the table, check the views by eye, and update
CAMERA_PORTS.

Usage::

    .venv\Scripts\python.exe cameras.py          # print index, role and port per camera
    .venv\Scripts\python.exe cameras.py --check  # open each camera and read a frame
"""

from __future__ import annotations

import json
import subprocess
import sys

# USB location of each camera, from Windows' DEVPKEY_Device_LocationInfo.
# These are PER MACHINE: a port on another laptop has a different location.
# Run `python cameras.py` to see what's plugged in where, check the view by eye,
# and put the location here. Add a role per camera (e.g. "top") as needed.
#
# "follower": the Lenovo FHD webcam that was ../so101's wrist camera, on this
# PC's port 001. On 13 Oct it was unmounted (looking at the floor); re-check
# the view once it is mounted to watch the follower.
CAMERA_PORTS = {
    "follower": "0080.0014.0000.001.000.000.000.000.000",
}


def dshow_devices() -> list[tuple[str, str]]:
    """(name, device path) of every DirectShow video input, in index order."""
    from comtypes import GUID
    from pygrabber.dshow_graph import IPropertyBag, SystemDeviceEnum
    from pygrabber.dshow_ids import DeviceCategories

    enum = SystemDeviceEnum().system_device_enum.CreateClassEnumerator(
        GUID(DeviceCategories.VideoInputDevice), dwFlags=0)
    out = []
    moniker, count = enum.Next(1)
    while count > 0:
        bag = moniker.BindToStorage(0, 0, IPropertyBag._iid_).QueryInterface(IPropertyBag)
        name = bag.Read("FriendlyName", pErrorLog=None)
        try:
            path = bag.Read("DevicePath", pErrorLog=None)
        except Exception:
            path = ""               # virtual cameras (OBS) have none
        out.append((name, path))
        moniker, count = enum.Next(1)
    return out


def instance_id(device_path: str) -> str:
    r"""\\?\usb#vid_17ef&pid_4831&mi_00#6&36250dec&0&0000#{guid}\global
    -> USB\VID_17EF&PID_4831&MI_00\6&36250DEC&0&0000"""
    parts = device_path.split("#")
    if len(parts) < 3:
        return ""
    return f"{parts[0].rsplit('\\', 1)[-1]}\\{parts[1]}\\{parts[2]}".upper()


def usb_locations() -> dict[str, str]:
    """Instance id -> LocationInfo, for every camera Windows has present."""
    script = ("Get-PnpDevice -Class Camera,Image -PresentOnly | ForEach-Object { "
              "$l = (Get-PnpDeviceProperty -InstanceId $_.InstanceId "
              "-KeyName 'DEVPKEY_Device_LocationInfo' -ErrorAction SilentlyContinue).Data; "
              "\"$($_.InstanceId)|$l\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                         capture_output=True, text=True, timeout=30).stdout
    return {iid.upper(): loc.strip() for iid, _, loc in
            (line.partition("|") for line in out.splitlines() if "|" in line)}


def survey() -> list[dict]:
    """One row per DirectShow device: index, name, location, role (or None)."""
    locs = usb_locations()
    role_of = {loc: role for role, loc in CAMERA_PORTS.items()}
    rows = []
    for index, (name, path) in enumerate(dshow_devices()):
        loc = locs.get(instance_id(path), "")
        rows.append({"index": index, "name": name, "location": loc, "role": role_of.get(loc)})
    return rows


def camera_indices() -> dict[str, int]:
    """{role: index} for every role in CAMERA_PORTS, or SystemExit naming what was found.

    The survey runs in a child process. Importing comtypes makes the calling
    thread a single-threaded COM apartment, and lerobot's camera threads then
    deadlock marshalling their DirectShow calls back to it (30 Sep: a recording
    hung with no output until killed). Keeping COM out of this process avoids it.
    """
    out = subprocess.run([sys.executable, __file__, "--json"], capture_output=True,
                         text=True, timeout=60)
    if out.returncode != 0:
        raise SystemExit(f"camera survey failed:\n{out.stderr.strip()}")
    rows = json.loads(out.stdout)
    found = {r["role"]: r["index"] for r in rows if r["role"]}
    if set(found) != set(CAMERA_PORTS):
        table = "\n".join(f"  index {r['index']}: {r['name']:<22} port {r['location'] or '-':<40} "
                          f"{r['role'] or ''}" for r in rows)
        missing = sorted(set(CAMERA_PORTS) - set(found))
        raise SystemExit(
            f"can't find the {', '.join(missing)} camera on its usual USB port.\n{table}\n"
            "If a camera was moved to another port, check the views by eye and update "
            "CAMERA_PORTS in cameras.py.")
    return found


def check() -> int:
    """Open each camera and read a frame. 0 if both work."""
    import cv2

    bad = 0
    for role, index in camera_indices().items():
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        ok = cap.isOpened() and any(cap.read()[0] for _ in range(10))
        cap.release()
        print(f"{role:>5} (index {index}): {'ok' if ok else 'WON\'T OPEN'}")
        bad += not ok
    if bad:
        print("A camera that won't open after a crash is usually stuck in its driver: "
              "unplug it, plug it back into the same USB port, and check again. "
              "Restarting the PC also clears it.")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    rows = survey()
    if "--json" in sys.argv:
        print(json.dumps(rows))
    else:
        for r in rows:
            print(f"index {r['index']}: {r['name']:<22} port {r['location'] or '-':<40} "
                  f"{r['role'] or ''}")
    sys.exit(0)
