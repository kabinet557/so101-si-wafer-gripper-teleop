r"""Precision console: leader arm + keyboard control of the follower, in a browser.

    .venv\Scripts\python.exe console.py            # real arms
    .venv\Scripts\python.exe console.py --sim      # simulated follower, nothing moves

Then use the page it opens (http://localhost:8780). The follower is not touched
until you press "Connect follower". Ctrl+C here: the follower returns to the
pose it had when connected, then goes limp.

See console/control.py for how a command becomes motion, and the README's
"Precision console" section for usage.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import webbrowser
from pathlib import Path

os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
sys.path.insert(0, str(Path(__file__).parent / "console"))

import measure  # noqa: E402
from control import Controller  # noqa: E402
from hardware import RealFollower, RealLeader, SimFollower, SimLeader  # noqa: E402
from server import serve  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="simulated follower, no hardware")
    ap.add_argument("--port", type=int, default=8780)   # litho-control uses 8765
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--grip-torque", type=int, default=250, help="gripper torque limit, of 1000")
    args = ap.parse_args()

    if args.sim:
        out = Path(__file__).parent / "outputs"
        measure.configure(out / "sim_measurements", out / "sim_runs")   # never mix with real data
        ctl = Controller(SimFollower(), leader_factory=SimLeader)
    else:
        ctl = Controller(RealFollower(args.grip_torque), leader_factory=RealLeader)
    loop = threading.Thread(target=ctl.run, name="control", daemon=True)
    loop.start()
    httpd = serve(ctl, "127.0.0.1", args.port)
    url = f"http://localhost:{args.port}"
    print(f"console ({'SIM' if args.sim else 'REAL ARMS'}) at {url}  -- Ctrl+C to stop", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nstopping: returning the follower to its start pose, then torque off", flush=True)
    finally:
        # a second Ctrl+C mid-return would drop the arm wherever it is
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        ctl.stop_flag.set()
        loop.join(timeout=30)
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
