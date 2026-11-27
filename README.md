# wafer_teleop

Teleoperation and camera-in-the-loop control for an SO-101 arm pair with a
silicon-wafer gripper. The white **leader** arm (5 V) is moved by hand, and the
black **follower** arm (12 V), which has the wafer jaw, copies it. A USB
webcam gives you camera frames for closed-loop control.

Everything here was run on the real hardware on 13 Oct 2026, on Windows 11
with Python 3.12 and lerobot 0.6.1.

## Setup on a new laptop

1. Install **Python 3.12** from python.org, with the `py` launcher.
2. Clone this repo and run the installer from its folder:
   ```powershell
   powershell -ExecutionPolicy Bypass -File install.ps1
   ```
   This creates `.venv`, installs `requirements.txt`, and copies
   `calibration\*.json` to `%USERPROFILE%\.cache\huggingface\lerobot\calibration\`,
   where lerobot looks for them. **No recalibration is needed:** the servos
   store their own homing offsets and limits, and `scan.py` checks that the
   files match them.
3. Plug in both arms (see the hardware section) and run the scan:
   ```powershell
   .venv\Scripts\python.exe scan.py
   ```
4. Point the camera config at the new laptop's USB port. Camera ports are
   **per machine**:
   ```powershell
   .venv\Scripts\python.exe cameras.py       # index, USB port and role of each camera
   ```
   Copy the webcam's port into `CAMERA_PORTS` in `cameras.py`, then confirm
   the view:
   ```powershell
   .venv\Scripts\python.exe vision\view.py   # live window, q to quit
   ```

The arm boards are found by **USB serial number** (`config.py`), which belongs
to the board, so they need no per-laptop setup. Their COM numbers will differ
on a new laptop, and that doesn't matter.

## Hardware

| | Follower (black) | Leader (white) |
|---|---|---|
| Board | Waveshare Bus Servo Adapter (A) | same |
| USB serial (CH343) | `5A7C117062` | `5AE6082977` |
| Supply | **12 V** barrel jack | **5 V** barrel jack |
| Jumper | **B** (USB–SERVO) | **B** (USB–SERVO) |
| Servos | STS3215, IDs 1–6, 1 Mbps | same |

- Each board needs USB-C **and** its own power supply. USB only powers the
  board's logic. The COM port can appear while the servos are unpowered, in
  which case `scan.py` reports "servos not answering". Never swap the two
  supplies.
- **Use data USB-C cables.** On 13 Oct, two cables turned out to be
  charge-only: the board then doesn't appear in Windows at all, not even as an
  unknown device. Label the good cables.
- The CH343 USB-serial driver installs itself on Windows 11. If a board shows
  up as an unknown device, install WCH's CH343SER driver.
- Camera: a Lenovo FHD webcam (it used to be `../so101`'s wrist camera). On
  13 Oct it was **unmounted** and looking at the floor. Mount it where it sees
  the follower, then check it with `vision\view.py`.

## Teleoperation

```powershell
.venv\Scripts\python.exe teleop.py --compare --seconds 30   # read both arms, nothing moves
.venv\Scripts\python.exe teleop.py --seconds 120            # teleoperate
```

Run it in a terminal you can see, because it tells you what to do:

1. **Start:** both arms resting on the bench and the gripper empty. The
   follower stiffens. It may sag a little first while lerobot configures it.
2. **Engage:** the follower holds still until the leader matches its pose:
   every joint within 25°, the gripper within 25 %, held still for 1 s. Every
   second it prints which leader joints to move, e.g.
   `move the leader's: roll +37, grip -86`. You have 2 minutes.
3. **Operate:** the follower copies the leader. The leader's trigger (the small
   hook on the handle) drives the wafer jaw: pull it in to close, let it out
   to open.
4. **Stop:** with 10 s left, fold the leader back to rest. At the end, or on
   Ctrl+C, the follower ramps back to its start pose and goes limp.

Safety behaviour:

- **Stale goals:** stored servo goals are set to the present pose before
  connecting, so turning torque on can't drive the arm to an old target.
- **Offsets:** at engage, the per-joint difference becomes an offset, so
  nothing jumps.
- **Wrist roll:** readings are compared modulo a full turn. The two arms'
  calibrations put 0° about 323° apart, which is really 37° physically.
- **Speed and range:** body joints are capped at 60°/s and the gripper at
  100 %/s, and every joint stays inside its calibrated range.
- **Bad readings:** a leader reading that jumps implausibly far in one cycle is
  ignored. If the leader stops answering, the follower stops.
- **Gripper torque:** limited to 25 % (`--grip-torque 250` of 1000). This is
  **not yet tuned for wafers**; tune it on scrap wafers first.
- **No collision guard:** there is no bench or floor check, so keep the
  follower clear yourself.
- **Connecting sags the arm:** never start a session while the gripper is
  holding a wafer.

## Precision console: COARSE + FINE modes

On this PC, run it from `C:\hf\automation\wafer_teleop` with the `../so101`
environment (`C:\hf\automation\so101\.venv\python.exe console.py`), or with
`.venv\Scripts\python.exe` after `install.ps1`:

```powershell
.venv\Scripts\python.exe console.py --sim     # simulated arms: try everything safely
.venv\Scripts\python.exe console.py           # real arms
```

This opens http://localhost:8780. It refuses to start if that port is taken
(litho-control's UI uses 8765). The follower isn't touched until you press
**Connect follower**. **Return & release**, or Ctrl+C in its terminal, ramps
the follower back to the pose it had when connected, then switches torque off.

| Mode | Input | What it's for |
|---|---|---|
| **COARSE** (key **C**) | the leader arm | Getting there. The follower mirrors the leader joint for joint, like `teleop.py`. On entry it holds until you pose the leader like it and hold still for 1 s; a yellow banner names the joints still to move. Capped at 60°/s. The leader trigger drives the gripper (optional). |
| **FINE** (key **F**) | keyboard + game controller | Doing the precise part, in **millimetres** in tool space, with level lock, axis locks and floor. Everything done here is **recorded**. |

**FINE moves in the arm's own frame**, not the base's fixed X/Y:
- **↑/↓: forward/back along the jaw's heading.** The jaw always lies in the
  arm's vertical plane, so this never turns the base, and never turns the
  wafer.
- **←/→: sideways,** an arc around the base. The SO-101 has no wrist yaw, so
  the wafer always turns with the base, about 0.2° per mm at 30 cm reach.
- **E/Q (or PgUp/PgDn): up/down.**
- **A/D: orbit**, a pure rotation of the base by the "orbit step" angle
  (anticlockwise / clockwise seen from above). Nothing else moves: in sim, a
  5° orbit changed shoulder_pan by exactly 5.00° and every other joint by at
  most 0.01°. The wafer swings with the arm. Holding its heading fixed in the
  room while orbiting is impossible with this gripper: there's no wrist yaw,
  and the jaw holds the wafer horizontally (the logs show the jaw axis 86–90°
  from straight down), so wrist roll would tilt the wafer, not turn it. Tap
  for a step; hold to glide at "orbit held °/s". On a controller, the right
  stick ↔ does the same.
- Everything "around the base" is measured from shoulder_pan's axis, which
  is 38.8 mm in front of the model's origin. Measured from the origin, a 5°
  orbit came out 3.4 mm off.
- "Forward" follows the arm's actual plane, which is found from
  shoulder_lift's axis. The tool point sits a few mm to the side of that
  plane, so "straight out from the base through the tool" would turn the base
  by 0.1° per 5 mm.

**Keyboard:**
- **Tap a move key** for one step. **Hold it** for a smooth glide at the
  "key held" speed until you release it: one continuous move, not stop-go.
  **Shift** divides the step or glide speed by 10.
- **1–5** set the step: 0.05 / 0.1 / 0.5 / 1 / 5 mm.
- **H** toggles level lock.
- **I/K/J/L** tilt. **[ ]** work the gripper. **Esc** holds.

**Game controller** (any standard pad, read by the browser):
- **Sticks:** the left stick moves forward/back and sideways, the right stick
  moves up/down, with a squared response so small deflections are very slow.
- **Gripper:** LT/RT open and close it.
- **Buttons:** the D-pad does 0.1 mm steps, LB/RB change the stick speed, B
  holds, holding Y for 1 s reverses, and View/Menu switch COARSE/FINE.
- **Dead-man:** stick input stops the arm if it isn't refreshed within
  0.25 s.

**Locks and presets for putting a wafer into a gap:**
- **Locks:** forward, sideways and height.
- **Slide:** level on, height and sideways locked, so only forward/back is
  possible.
- **Lower:** level on, forward and sideways locked, so only up/down is
  possible.
- **Free:** unlocks all.

The workflow:
1. COARSE: bring the wafer near the stage, with the jaw pointing into the gap.
2. FINE: press **H** (horizontal).
3. **Slide**, then hold ↑.
4. **Lower**, then tap Q.
5. **[** to release.
6. **Retreat** (Shift+R) backs away without the wafer.

**Saved poses:** "Save here", then "Go". The move lifts first, travels, then
makes its last 10 mm (configurable) straight down at 3 mm/s, always from the
same side for consistent backlash. The path is checked before moving.

**Reverse and Retreat.** FINE records the commanded tool path and gripper
from the moment it's entered. **Reverse** (button, **R**, or hold Y) plays it
backwards to that point, gripper included. **Retreat** (button or **Shift+R**)
retraces the same path but leaves the gripper as it is; use it to back away
after releasing a wafer. Both return to where FINE started, never to the
leader: the leader is ignored in FINE, and returning to COARSE re-engages
only once you pose the leader like the follower again. For example: in FINE you descend, open the jaw and move away (placing
the wafer). Reverse then moves back, closes the jaw, rises, and ends exactly
where FINE started.
- **The jaw comes first.** At the end of every gripper action, playback waits
  until the jaw has reached its command or stalled for 0.6 s (on the wafer, up
  to 4 s), so it never lifts before it has gripped.
- **Interrupting:** any key, stick or HOLD pauses it, and Reverse carries on
  later.
- **When it finishes,** the recording restarts at that point. "Restart
  recording here" moves the return point to the current pose.
- **Smooth glides:** Reverse keeps the recorded path exactly but replans its
  timing. Each stretch between gripper actions becomes one glide with a
  smoothly ramped start and stop, rather than replaying the original
  stop-and-go of individual key presses. On the real arm (14 Oct), replaying
  the original timing made the loaded shoulder lurch at every stop: it trails
  its command by about 2.4° (about 10 mm at the tool) while moving and
  catches up when it stops. The tool bobbed between 1 and 12 mm low.
- **Speed limits:** each glide is slow enough for "reverse mm/s" (default
  4), 15 mm/s² of acceleration, and "any joint ≤ °/s" (default 8). The
  whole path is checked with the IK before anything moves.
- **Lookahead:** commands are sent 0.1 s ahead ("lag lookahead"), so the
  servos' lag lands the arm on time. In `../so101`, lookahead halved replay
  lag.
- **Re-teaching flat mid-recording is fine:** the recording stores joint
  angles, and the wafer normals are recomputed when you re-teach.
- **Near full reach everything is worse:** small tool moves need big joint
  moves there. The wobbly run went from X = 340 to 251 mm, which needed 82° of
  shoulder rotation for 90 mm. Do precise work closer in where you can, and
  turn droop correction on to remove the sag.

The page shows the mode, top and side views (actual, commanded, recorded and
planned paths, with S marking the FINE start), a level bubble, the joints, and
the measurement tables.

### How "flat" works

Put the wafer flat on the surface and press **Teach flat**. The console records
which direction in the jaw's frame points up at that moment, and level lock
then keeps that direction vertical. shoulder_lift, elbow_flex and wrist_flex
rotate about parallel axes, so constant errors in their zero calibration, or in
how the jaw holds the wafer, all cancel out in teaching. The remaining limits
are encoder resolution (0.088° per joint) and sag, which droop correction
removes. Re-teach after changing how the wafer sits in the jaw.

### How a command becomes motion (`console/control.py`, 50 Hz)

1. **Goal:** set by the keyboard, the controller (velocity), a saved-pose
   path, or Reverse playback, then constrained (locks, floor, level).
   COARSE skips steps 1-5 and commands the joints directly.
2. **Speed/acceleration limiter:** moves a setpoint toward the goal in a
   straight line and stops on it exactly.
3. **Two low-pass stages (τ):** round off the acceleration steps.
4. **IK:** tool position plus wafer normal gives the 5 joints. That's exactly
   5 constraints for 5 joints (`console/cartesian.py`), solved in 0.3 ms
   warm-started.
5. **Awkward poses:** near full reach, or with the arm fully folded, a small
   tool step needs big joint steps. FINE then **slows down** so that no joint
   exceeds 25°/s. It refuses a move only if the IK genuinely can't reach the
   target, or would flip to another arm configuration; the message names a
   joint at its limit. An earlier guard refused steps based on IK
   conditioning, and blocked moves in perfectly good poses on the real arm
   (14 Oct). Until flat is taught, the held normal is the jaw's own axis,
   which is the wrist-roll axis, and the conditioning measure is near zero
   everywhere in that case.
   **Wrist roll is pinned.** Until flat is taught, FINE holds the jaw's current
"up" direction, which is perpendicular to the roll axis. It used to hold the
jaw axis itself, which *is* the roll axis, and that left roll free: on the
real arm it wandered across −15° to +29° during FINE moves, spinning the wafer
about the jaw. The IK also starts each step from the pure base rotation, which
keeps it out of a near-ambiguity (more base turn made up with roll) that
appears when the wafer is level.
   **The held orientation turns with the arm about the vertical.** The SO-101
   has no wrist yaw, so holding a non-vertical normal's heading fixed would
   lock shoulder_pan and rule out sideways moves. Tilt is still held exactly,
   and a level (vertical) normal is unaffected.
6. **Droop correction (optional):** an integrator nudges each joint's goal
   until its encoder reads what was commanded.
7. **Safety:** joint range clamp, gripper torque limit, controller dead-man
   (stick commands expire after 0.25 s), and a hold if the UI stops
   responding (COARSE drops to FINE and holds).

`tests/sim_check.py` runs all of this against simulated arms. The follower
has gravity sag, backlash, 4096-count encoders, and a wafer the jaw stalls on
at 85 %. Results on 14 Oct, all 18 checks passing:
- **COARSE** engages only once the leader is held still, then mirrors it.
- **Jogs** land exactly, and the controller stick moves then stops.
- **Place-then-Reverse** returns to the FINE start exactly. The jaw stalled
  on the wafer at 4.7 s, and the rise began at 6.3 s.
- **Droop correction** cuts the tool error from 5.0 mm to 0.32 mm, the
  encoder-count floor at that reach.
- **Saved-pose moves** arrive from above.
- **Edge of reach:** an out-of-reach target stops without a jump, and the arm
  can get back from there.

On the real arm (13 Oct), the console's first run froze at the folded rest
pose; that cause is fixed. The current version (COARSE/FINE, Reverse) hasn't
run on the real arm yet.

### Wobble in forward/back and up/down moves (14 Oct)

**What it is** (real-arm run logs, 03:33 session):
- **Gravity sag:** the tool sits 11–15 mm below its command (sag, with droop
  correction off).
- **The sag changes during loaded moves:** in forward/back and up/down moves
  the height error swings by a median of 3.8–4.7 mm, up to 15.7 mm. In
  sideways moves it swings 0.0 mm, because they don't change the gravity load.
- **The fast jitter is small everywhere** (0.24–0.43 mm RMS), so the visible
  wobble is the slow bob.
- **Most of the bob is a predictable following error:** each loaded joint
  trails its goal by about 0.12–0.17 s, plus a step of about 0.4–0.55° that
  flips with the direction of motion (gear backlash and friction). Fitting
  `err = -lag*v - dir*sign(v) + c` halves the error spread (shoulder 1.08° →
  0.49°, elbow 1.18° → 0.61°, wrist 0.90° → 0.35°).
- **Gravity torque alone barely helps:** fitting the 161 settled samples
  against it only reduced the held-out spread from 0.58° to 0.57° on the
  shoulder.

**Why** (research: [SO-ARM100 #24](https://github.com/TheRobotStudio/SO-ARM100/issues/24),
[STS3215 tests](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/),
[ST3215 wiki](https://www.waveshare.com/wiki/ST3215_Servo)). The STS3215 has
about 1° of backlash and a deadband of about 10 counts (0.9°), and it ignores
smaller errors. Under load, the error builds up until the servo's "minimum
startup force" kick breaks static friction, and the joint lurches. This is
stick-slip, which fits everything measured earlier:
- higher P was worse;
- D = 0 was better;
- lower acceleration was smoother;
- command rate made no difference.

**What the console does about it:**
1. **Anti-wobble feed-forward** (`console/motion_model.py`, on by default).
   Each joint's goal is sent ahead by its measured lag, and its backlash is
   pre-loaded on the side it's moving toward. That direction is held after
   the joint stops, so the arm doesn't step back. Coefficients are fitted
   from your own run logs, using the "Refit from logs" button. In sim, it cut
   the bob's spread from 1.13 to 0.47 mm.
2. **Servo tuning on the loaded joints** (lift, elbow, wrist flex): P, D and
   minimum startup force, written during the existing torque-off moment at
   Connect, with no extra sag. Presets:
   - **Stock:** 16/32/16.
   - **Low kick:** 16/0/5.
   - **Issue #24:** 8/0/5. Lower P also means more sag, so expect it to need
     droop correction.

   The UI shows what the servos actually hold. Startup force is written as a
   single byte at address 24, so the neighbouring register 25 is untouched.
3. **Measure, don't guess.** The A↔B test now logs **wobble** (the spread of
   the tool error while moving) together with the servo settings and
   feed-forward state. Supply voltage is shown per joint: sag under load is
   another known cause of twitching.

**Not done yet:**
- Servo-side speed profiles with sparse goals (Goal Speed register 46, plus
  Acceleration), as an alternative to streaming at 50 Hz.
- A shoulder counterbalance spring: hardware.

### Tuning smoothness

Measure, change one thing at a time, and compare. Save two poses roughly
where the real work happens, then run **A↔B test**. It moves A→B→A… with the
current settings and logs to `measurements/tuning.jsonl` (shown in the UI):

- **Roughness:** RMS of the tool's velocity above 2 Hz while moving, in mm/s.
  This is the jitter you see.
- **Tracking:** actual minus commanded while moving, in mm. This is lag plus sag.
- **Settle error:** at rest at each end, in mm. This is what precision needs.

The knobs, roughly in order of effect:

| Knob | What it trades |
|---|---|
| Max speed | Lower is smoother. In `../so101`, tracking error fell from 5.3° to 1.4° going from 136 to 45 °/s; most of what remains is sag, not speed. |
| Accel | Lower is gentler at starts and stops, but each move takes longer. |
| Smoothing τ | Higher is rounder, but adds about 2τ of lag. Leader feel suffers above ~0.1 s. |
| Servo accel (register) | `../so101` measured 24 as ~25 % smoother than lerobot's 254, with less lag. |
| Tremor filter / speed gain | Only for the leader: how still a still hand looks, against lag when you move. |
| Droop correction | Settle error; watch for hunting (joint error flickering ±1 count) |

From `../so101`: the servo command rate and its P gain made **no**
difference to roughness. What remains, about 2°/s, is stick-slip and backlash
in the gearboxes. Software can only avoid exciting them: slower moves, gentler
acceleration, and always arriving from the same side.

### What gets measured, and what's still to measure

The precision budget is **1 mm at the tool** and **flat** at the end pose.
The model is built up as you work, in `measurements/` (committed):

| Quantity | Why | How | Status |
|---|---|---|---|
| Sag per joint vs. pose | Biggest error source: 10–15 mm in `../so101` | Each time the arm settles, `settled.jsonl` records commanded vs. encoder angle per joint | automatic |
| Backlash per joint | Direction-dependent error | The same samples, split by the direction each joint last moved | automatic |
| Residual with correction on | Does droop correction reach the encoder floor? | The same samples, with correction on | automatic |
| Encoder floor | Hardware limit: 0.088°/count, about 0.3–0.5 mm at the tip | Fixed | known |
| Smoothness vs. settings | Choosing the knobs above | A↔B test, `tuning.jsonl` | on demand |
| Every control cycle | Anything later: lag, sag vs. load, heating | `runs/*.csv` (not committed) | automatic |
| Servo load / temperature | Sag grows with load; servos weaken when hot | Read at 2 Hz, stored with each settled sample | automatic |
| Flat reference | Level lock | Teach flat (`flat.json`) | on demand |
| **Model / mounting error** (link lengths, joint zeros, wafer jaw's tool point) | The encoders can't see it: "actual" is computed through the same model | Touch-off: jog the jaw tip onto marks with known spacing on a printed grid, record points, fit the joint zeros and tool point | **next** |
| **Real tilt vs. reported tilt** | Checks level lock end to end | Put the wafer down at several places across the workspace; look for a gap or rocking | **next** |
| **Repeatability at the tool** | The true 1 mm test | Return to a saved pose 10× from different starts, over a mark on paper; check by eye or with a feeler gauge | **next** |
| **Load effect** (wafer vs. empty) | Sag changes with payload | Settled samples, tagged by gripper state | **next** |

## Closed-loop control

- `follower.py`: the safe way to command the follower from code.
  `FollowerArm` connects (clearing stale goals and limiting gripper torque),
  then gives you `read()`, `step(target)` for streaming targets from a control
  loop (clamped and speed-limited), `move_to(target)`, and `home()`. Units are
  degrees for the body joints (0 = midpoint of each calibrated range) and
  0–100 % for the gripper, where 0 is open and 100 is closed.
- `closed_loop.py`: a template loop: newest camera frame, then joint read, then
  `controller()`, then `arm.step()`. Fill in `controller()`. The default is a
  dry run with the arm limp and nothing written, which reports timing.
  Measured on 13 Oct: 30 Hz, frames 6 ms old (median, 32 ms max) when used,
  joint reads 1.6 ms.
  ```powershell
  .venv\Scripts\python.exe closed_loop.py                 # dry run
  .venv\Scripts\python.exe closed_loop.py --live --seconds 30
  ```
- `vision/camera.py`: a threaded capture that always returns the **newest**
  frame and the time it arrived. Reading on demand lets the driver's buffer
  fill and hands you frames that are several frames old.
- `vision/detect.py`: finds ArUco markers and estimates their pose.
  `vision/markers.py` prints the marker sheet and ChArUco board (PDF).
  `vision/calib_intrinsics.py` calibrates the lens. `vision/calib/follower_intrinsics.json`
  is this webcam's calibration at 1280×720 (0.66 px RMS), done in `../so101`.
  It's still valid as long as it's the same physical camera and resolution.
- `kinematics.py` and `urdf/`: numpy forward and inverse kinematics from the
  official SO-101 URDF. lerobot's own solver needs `placo`, which has no
  Windows build. **The tool point is the stock SO-101 gripper's, not the wafer
  jaw's:** measure the offset before trusting tool positions.
- **No hand-eye calibration yet:** there is no camera-to-arm calibration,
  because the camera isn't mounted. `../so101/vision/handeye.py` is the method
  that was used for the wrist mount.

Camera gotchas, measured in `../so101`:

- **MJPG must be set last.** Setting the size or frame rate after it silently
  reverts to YUY2 at 10 fps. `vision/camera.py` handles this.
- **The OpenCV build is headless.** lerobot brings `opencv-python-headless`, so
  `cv2.imshow` doesn't work. `vision/display.py` draws windows with Tkinter
  instead. Don't install the GUI OpenCV alongside it.
- **Keep camera lookup out of camera processes.** Don't import
  comtypes/pygrabber into a process that also reads cameras through lerobot,
  because it deadlocked a recording. `cameras.camera_indices()` runs its lookup
  in a child process for this reason.
- **A camera stuck after a crash:** unplug it and plug it back into the same
  port, or reboot.

## Calibration

`calibration/` holds the lerobot calibration files, which `install.ps1`
copies into place:

- `wafer_follower.json`: the body joints from `../so101`'s `arm0` (5 Oct). The
  gripper is set to **2860 (open stop) – 3766 (closed)**. The open stop is
  repeatable to about 10 counts over four holds. Closed is 3720–3780,
  depending on how hard the jaw is squeezed. A by-hand recording overshot the
  open stop once (2681), so the range was set directly.
- `wafer_leader.json`: `../so101`'s `leader0` (30 Sep). Its wrist-flex range
  was recorded narrow. That doesn't matter, because lerobot doesn't clip body
  joints in degree mode, and the engage offset absorbs the shifted 0°.

The wafer jaw closes toward the **high** end of its servo's travel, while the
leader's trigger closes toward the **low** end. So teleop flips the gripper
(`INVERT_GRIPPER` in `config.py`).

After changing the gripper, re-record its range. This keeps the body
calibration and writes the new limits to servo 6:

```powershell
.venv\Scripts\python.exe calibrate.py follower --seconds 20   # open/close fully by hand while it records
.venv\Scripts\python.exe calibrate.py follower --grip-range 2860 3766
```

**Wrist roll recentred (14 Oct).** The follower's wrist roll had been
calibrated in `../so101` with the wrist camera fitted. With the wafer jaw it
rested at +150.9°, close to the arm model's +162.8° limit, so tool-space moves
ran out of roll. Servo 5's zero (homing offset 400 → −1979) was rewritten with
torque off, so the resting orientation now reads 0°, with about ±157° of room.
No other joint changed. `../so101`'s `arm0.json` no longer matches servo 5.
The leader's wrist roll was then recentred the same way, at rest (homing
1697 → −360; it read +179.2°). Otherwise the two arms' roll readings would
have been ~173° apart when posed alike, and neither COARSE nor `teleop.py`
would engage (both need 25°). Both now read 0.0° resting alike; before the
change they read ~36° apart. `../so101`'s `leader0.json` no longer matches
the leader's servo 5.

After changing calibrations, copy `%USERPROFILE%\.cache\huggingface\lerobot\calibration\...\wafer_*.json`
back into `calibration/` and commit them.

If `scan.py` reports that a servo's homing offset differs from the file, that
arm was recalibrated or a servo was swapped. It needs a full
`lerobot-calibrate --robot.type=so101_follower --robot.id=wafer_follower`
(or `--teleop.type=so101_leader --teleop.id=wafer_leader`).

## Files

| File | What it does |
|---|---|
| `config.py` | Board serial numbers, calibration ids, gripper inversion |
| `scan.py` | Read-only health check of both arms |
| `console.py`, `console/` | Precision console: leader + keyboard + browser UI, constraints, measurements |
| `tests/sim_check.py` | The console's controller against the simulated follower |
| `teleop.py` | Leader → follower teleoperation (`--compare` reads only) |
| `follower.py` | Safe connect, read and move API for the follower |
| `closed_loop.py` | Camera + arm control loop template |
| `calibrate.py` | Re-record the follower gripper range, keeping the body calibration |
| `cameras.py` | Find webcams by USB port |
| `vision/` | Threaded camera, viewer, ArUco markers and detection, lens calibration |
| `kinematics.py`, `urdf/` | SO-101 forward and inverse kinematics |
| `install.ps1`, `requirements.txt` | Environment and calibration setup |

Origin: built from `../so101` (`hackerfabiitb/robotic-sample-movement`,
branch `teach-and-repeat`), which has the full history of these arms, plus
dataset recording and policy training.
