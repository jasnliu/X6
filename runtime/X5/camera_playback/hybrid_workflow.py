"""Hardware-only adapter between the existing playback UI and hybrid worker."""
import math
import time
from dataclasses import replace

import numpy as np

from centering.motors import MOTOR_RUNNING_STATE
from safe_zone.geometry import MEMBERSHIP_BUFFER_M
from strike_lab.config import StrikeGoal
from .hybrid_strike import HybridSession, load_tuning
from .tempo import (CONTINUOUS_WAIT_PHASE, CONTINUOUS_OUT_PHASE, CONTINUOUS_RETURN_PHASE,
                    SYNC_BPM, SYNC_PERIOD)
from .playback_transport import PlaybackMotors
from .recording_only import refresh_feedback
from .strike import StrikePlan, _path_inside
from . import snare_workflow as snare


RESTORING = 'HYBRID LEAVING MIT SESSION'
FINISHING = 'HYBRID FINISHING RETURN'
FAULT = 'HYBRID HOLD FAULT'
SYNC_CALIBRATION = 'RIDE + HI-HAT SYNC CALIBRATION'
SYNC_RETURN = 'SYNC CALIBRATION FINISHING RETURN'
# The lab's default 12-degree corridor silently truncated the original beat
# search at 11 degrees. Allow the next integer goal (12), retaining one degree
# of emergency margin and every geometric, torque and speed constraint.
HARDWARE_SEARCH_HARD_DEPTH_DEG = 13.
SWING_DEPTH_BOOST_DEG = .5


def enabled(app):
    return getattr(app, 'hybrid_enabled', False)


def engaged(app):
    return (getattr(app, 'hybrid_session', None) is not None
            or getattr(app, 'hybrid_restoring', False) or getattr(app, 'phase', None) == FAULT)


def prepare(app):
    """Reuse the accepted camera pose, never experiment's record3 preparation."""
    tuning = getattr(app, 'hybrid_tuning', None) or load_tuning()
    parameters, rules, limits = tuning
    limits = replace(limits, hard_depth_deg=HARDWARE_SEARCH_HARD_DEPTH_DEG)
    tuning = parameters, rules, limits
    plan = app.strike_plan
    anchor = plan.anchor_joints.copy()
    # Intersect the already-validated path with the beat's bounded search
    # corridor. Do not silently widen either the geometric or experiment limit.
    lower = max(float(plan.targets[-1][6]), anchor[6]-math.radians(limits.hard_depth_deg))
    upper = min(float(app.upper[6]), anchor[6]+math.radians(limits.upper_excursion_deg))
    upper_pose = anchor.copy()
    upper_pose[6] = upper
    if not _path_inside(app.hill_ik.model, app.hill_ik.zone, anchor, upper_pose):
        upper = float(anchor[6])
    targets = []
    for target in plan.targets:
        try:
            StrikeGoal(math.degrees(anchor[6]-target[6])).validate(rules, limits, anchor[6])
        except ValueError:
            break
        targets.append(target)
    if not targets:
        raise ValueError('No 5-degree hybrid search target fits the validated limits')
    app.strike_plan = StrikePlan(anchor, tuple(targets))
    app.hybrid_anchor = anchor
    app.hybrid_tuning = tuning
    left = snare.session(app)
    options = {} if left is None else {'snare_clock': left.clock}
    if getattr(app,'generated_mode',False):options['recovery_bounds']=(float(app.lower[6]),float(app.upper[6]))
    app.hybrid_session = HybridSession(app.bus, float(anchor[6]), lower, upper, tuning, **options)
    if isinstance(app.bus, PlaybackMotors):
        # Geometry/process creation can exceed the GUI's 300 ms watchdog.
        # Query and independently verify fresh feedback before any release;
        # do not reinterpret stale samples or increase the watchdog timeout.
        refresh_feedback(app.bus, .10)
    app.hybrid_seen_completed = 0
    app.hybrid_seen_bottoms = 0
    app.hybrid_main_count = 0
    app.hybrid_stopping = False
    app.hybrid_restoring = False
    print(f'HYBRID J7: experiment hardware tuning; kick {parameters["kick_torque"]:g} Nm / '
          f'{parameters["kick_time"]*1000:g} ms; {limits.hz:g} Hz; '
          f'search 5° through {5+len(targets)-1}°; hard corridor {limits.hard_depth_deg:g}°; fixed camera anchor; '
          f'{app.strike_bpm:g} BPM swing permits partial returns after 4° rebound', flush=True)


def begin_search(app):
    app.control = None
    app.hold_until = None
    if getattr(app, 'hybrid_session', None) is None:
        prepare(app)
    session = app.hybrid_session
    app.hybrid_expected_count = session.status.count+1
    app.strike_hit_pending = None
    app.strike_attempt_motion_seen = False
    app.strike_attempt_started_at = None  # Set from worker's actual release time.
    app.strike_attempt_returned_at = None
    app.strike_sound_deadline = None
    session.request('search', math.radians(app._current_strike_degrees()))
    app.phase = 'STRIKE MOVING OUT'
    app.status.set(f'Hybrid hit search: J7 −{app._current_strike_degrees()}° '
                   '— waiting for fresh settled hold, then impulse/coast/catch/return')


def sync_search(app, status=None):
    session = getattr(app, 'hybrid_session', None)
    if session is None or not app.strike_active:
        return False
    s = session.status if status is None else status
    if s.error or s.count < app.hybrid_expected_count:
        return False
    app.strike_attempt_started_at = s.released_at
    app.strike_attempt_motion_seen |= s.peak_drop >= math.radians(3.)
    # Audio may run before the display tick; timestamp gating must still use
    # the actual completed return, not a delayed Tk observation.
    app.strike_attempt_returned_at = s.returned_at
    return True


def boosted_swing_target(app, detected_degrees):
    """Add depth once, only after a successful search; retain the same anchor.

    The session corridor already intersects the validated geometry and J7
    bounds. Reuse its normal goal validation, never expand it for the boost.
    """
    degrees = float(detected_degrees) + SWING_DEPTH_BOOST_DEG
    amount = math.radians(degrees)
    app.hybrid_session.controller.validate_depth(amount)
    target = app.strike_plan.anchor_joints.copy()
    target[6] -= amount
    return degrees, target


def start_sync_calibration(app):
    individual = getattr(app, 'individual_sync', None)
    if individual is not None:
        individual.start()
        app._refresh_buttons()
        return
    sync = getattr(app, 'hihat_sync', None)
    if sync is None:
        raise RuntimeError('Ride/hi-hat timing calibrator is missing')
    app.sync_instrument = 'hihat'
    app.sync_calibrating = True
    app.sync_finish_request = None
    app.hybrid_main_count = app.hybrid_seen_bottoms = app.hybrid_seen_closed = 0
    # The worker and hi-hat scheduler receive exactly the same future bottom
    # deadline. Leave time for IPC and the unchanged downstroke prediction.
    epoch = time.monotonic()+1.
    sync.start_calibration(epoch)
    app.hybrid_session.request('calibrate', math.radians(app.continuous_strike_degrees), epoch)
    app.phase = SYNC_CALIBRATION
    message = (f'Ride + hihat timing calibration: {SYNC_BPM:g} BPM simultaneous pairs; '
               'waiting for two consecutive good ride/hi-hat pairs within 15 ms; '
               'single-instrument detections ignored; snare and bass idle')
    app.status.set(message)
    app.result_status.set(message)
    app._refresh_buttons()
    print(message, flush=True)


def tick_sync_calibration(app, s, now):
    sync = app.hihat_sync
    if app.sync_finish_request is None:
        sync.observe(s, now)
        if not sync.calibration_complete:
            return
        advance = sync.finish_calibration()
        app.sync_finish_request = app.hybrid_session.request('finish')
        app.sync_finish_started = now
        app.phase = SYNC_RETURN
        next_stage = ('verification Center + Relax' if getattr(app, 'verify_calibration', False)
                      else f'{app.strike_bpm:g} BPM swing (no snare offset)')
        message = (f'Ride + hihat synchronized: fixed advance {advance*1000:+.1f} ms; '
                   f'finishing return before {next_stage}')
        app.status.set(message)
        app.result_status.set(message)
        print(message, flush=True)
        return
    # Keep the existing worker powered at its anchor. Never restore modes or
    # center/relax between calibration and swing; wait for fresh settled proof.
    if now-app.sync_finish_started > 3.:
        raise RuntimeError('Synchronization handoff did not finish returning')
    if (s.request_id >= app.sync_finish_request and not s.swing and s.ready
            and s.sample is not None and now-s.sample.at <= .020
            and now-app.sync_finish_started >= SYNC_PERIOD/2 and snare.finished(app)):
        if getattr(app, 'verify_calibration', False):
            request_stop(app, 'Verification: hi-hat timing calibration completed; no swing requested')
        else:
            start_swing(app, app.swing_events)


def start_swing(app, events):
    sync = getattr(app, 'hihat_sync', None)
    if sync is not None:
        # Validate/seed the fixed learned offset before starting either arm.
        # No hi-hat edge or bass kick until the actual ride pickup establishes epoch.
        sync.start(sum(e[2] for e in events)/sum(bool(e[1]) for e in events))
    app.sync_calibrating = False
    snare.start(app)
    app.hybrid_main_count = app.hybrid_seen_bottoms = 0
    app.hybrid_seen_closed = 0
    app.hybrid_session.request('swing', math.radians(app.continuous_strike_degrees), events)
    bass = ('bass on 1/2/3/4; clockwise PWM 180/255 for 50 ms then released, no calibration'
            if getattr(app, 'bass_drum_enabled', True) else 'bass OFF (motor 1 idle)')
    message = (f'HYBRID swing depth {app.continuous_strike_degrees:g}° '
               f'(first detected +{SWING_DEPTH_BOOST_DEG:g}°): '
               f'{app.strike_bpm:g} BPM swing + hi-hat + random 11° snare; {bass}; '
               '4° minimum rebound before partial-return releases')
    app.status.set(message)
    app.result_status.set(message)
    app._refresh_buttons()
    print(message, flush=True)


def request_stop(app, detail='Stop requested'):
    if getattr(app,'generated_mode',False):
        # A calibration/scheduling failure must retain the MIT owners for the
        # new explicit checked rest-return, not join them and auto-center.
        app.emergency_hold(detail);return
    snare.finish(app)
    if getattr(app, 'hybrid_stopping', False) or getattr(app, 'hybrid_restoring', False):
        return
    app.strike_active = False
    app.strike_sound_deadline = None
    app.control = None
    app._stop_hihat_sequence()
    app.hybrid_stop_request = app.hybrid_session.request('finish')
    app.hybrid_stopping = True
    app.continuous_stop_requested = True
    app.phase = FINISHING
    app.status.set(detail+' — finishing hybrid return, then Center + Relax')
    print(app.status.get(), flush=True)
    app.center_relax_button.config(state='disabled')


def close(app):
    session = getattr(app, 'hybrid_session', None)
    if session is not None:
        session.stop()  # Ownership is retained if joining fails.
        app.hybrid_session = None


def fault(app, message):
    """Never let inherited CSP recovery write into an active/unknown MIT mode."""
    if getattr(app,'generated_mode',False):
        app.emergency_hold('Hybrid fault: '+str(message));return
    snare.finish(app)
    first = app.phase != FAULT
    if first and getattr(app, 'beat_evidence', None) is not None:
        app.beat_evidence.faults.append(dict(t=time.monotonic(), source='hybrid', message=str(message)))
    app.control = app.setup = None
    app.strike_active = False
    app.strike_sound_deadline = None
    app.continuous_strike_active = False
    app._stop_hihat_sequence()
    try:
        close(app)
    except Exception as exc:
        message = str(message)+'; worker stop failed: '+str(exc)
    if first:
        app.hybrid_fault_hold = None
        app.hybrid_fault_last_send = 0.
        if app.bus and app.bus.active and app.bus.fresh():
            app.hybrid_fault_hold = float(app.arm()[6])
    # The worker faults to a current-pose hold. Do not initiate new motion from
    # an unverified controller state. Emergency Relax remains available.
    app.phase = FAULT
    app.hybrid_stopping = False
    app.status.set('HYBRID FAULT: '+str(message)+' — stopping strikes; '
                   'holding while recovering position control for Center + Relax')
    if first:
        print(app.status.get(), flush=True)
    maintain_fault(app, time.monotonic())


def recover_to_center(app):
    """Join the faulted worker and center in the confirmed current mode.

    No fresh feedback means wait/hold, never disable the arm in mid-air.
    """
    if not app.bus or not app.bus.active or not app.bus.fresh():
        return
    now = time.monotonic()
    if now-getattr(app, 'hybrid_recovery_try_at', 0.) < 1.:
        return
    app.hybrid_recovery_try_at = now
    try:
        close(app)
        q = app.arm().copy()
        app.hybrid_anchor = q
        if getattr(app, 'single_run_mode', False):
            begin_center_return(app)
            return
        app.hybrid_csp_at = app.bus.restore_right_joint7_csp(float(q[6]))
        app.hybrid_restoring = True
        app.hybrid_restore_deadline = time.monotonic()+2.
        app.hybrid_last_enable = time.monotonic()
        app.phase = RESTORING
        print('HYBRID RECOVERY: confirming CSP at measured pose, then centering; not relaxed', flush=True)
    except Exception as exc:
        print('HYBRID RECOVERY WAIT: '+str(exc)+'; NOT relaxed', flush=True)


def begin_center_return(app):
    """Keep MIT powered all the way to center; no off-center CSP handoff."""
    if getattr(app,'generated_mode',False):
        app.return_to_rest();return
    dual = getattr(app, 'dual', None)
    if dual is not None:
        # Blocking worker joins/geometry/feedback refresh must finish BEFORE
        # starting J7's original clock. Nothing may delay J1-J6 after that.
        dual.prepare_return()
    mode = app.bus.right_joint7_mode_readback()
    if mode == 0:
        app.bus.begin_mit_center_return(app.hybrid_tuning[0]['load_torque'])
    elif mode != 5:
        app.bus.request_right_joint7_mode_readback()
        raise RuntimeError('Waiting for J7 mode before controlled center return')
    app.hybrid_restoring = app.hybrid_stopping = False
    app.continuous_strike_active = False
    app._cancel_continuous_striking()
    app.begin_stage('CENTER RELAX RECENTERING', app.center_goal)
    app.status.set('Hybrid stopped; J7 stays powered in its current mode until verified center, then relax')
    print(app.status.get(), flush=True)


def maintain_fault(app, now):
    # A GUI-detected failure may stop an otherwise healthy worker halfway
    # through its torque pulse. Replace that retained command with a fixed
    # live-pose hold AFTER joining. Never enable, rebase repeatedly, or recenter.
    q = getattr(app, 'hybrid_fault_hold', None)
    if (q is not None and app.bus and app.bus.active
            and getattr(app, 'hybrid_session', None) is None
            and now-app.hybrid_fault_last_send >= .1):
        try:
            app.bus.hold_right_joint7_unknown_mode(q)
        except Exception as exc:
            app.status.set('HYBRID FAULT: hold delivery failed — use physical stop: '+str(exc))
        app.hybrid_fault_last_send = now


def tick(app, now):
    if app.phase == FAULT:
        maintain_fault(app, now)
        if getattr(app, 'single_run_mode', False):
            recover_to_center(app)
        return
    if getattr(app, 'hybrid_restoring', False):
        state = app.bus.right_joint7_operating_state()
        if (app.bus.right_joint7_mode_readback() == 5 and state is not None
                and state[0] == MOTOR_RUNNING_STATE and state[1] >= app.hybrid_csp_at):
            app.hybrid_restoring = False
            app.hybrid_stopping = False
            app.continuous_strike_active = False
            app._cancel_continuous_striking()
            app.begin_stage('CENTER RELAX RECENTERING', app.center_goal)
            app.status.set('Hybrid stopped; position mode confirmed — centering, then relaxing')
        elif now > app.hybrid_restore_deadline:
            fault(app, 'Position-mode confirmation missing after hybrid return')
        elif now-app.hybrid_last_enable >= .1:
            app.hybrid_csp_at = app.bus.reassert_right_joint7_csp_hold(float(app.hybrid_anchor[6]))
            app.hybrid_last_enable = now
        return
    session = getattr(app, 'hybrid_session', None)
    if session is None:
        return
    s = session.status
    if s.error:
        fault(app, s.error)
        return
    if s.sample is not None and now-s.at > .1:
        fault(app, 'Hybrid worker status heartbeat stale')
        return
    limit = math.radians(app.hybrid_tuning[2].held_joint_drift_deg)
    if np.max(np.abs(app.arm()[:6]-app.hybrid_anchor[:6])) > limit:
        fault(app, 'J1-J6 moved beyond the experiment held-joint limit')
        return
    if app.continuous_strike_active and s.closed_count > getattr(app, 'hybrid_seen_closed', 0):
        app.hybrid_seen_closed = s.closed_count
        print(f'J7 STRIKE LOW strike {s.closed_count} [{s.closed_label}, hybrid]: '
              f'{math.degrees(s.closed_peak):.2f} deg down from anchor; '
              f'lowest J7 encoder: {math.degrees(app.hybrid_anchor[6]-s.closed_peak):.2f} deg; '
              f'commanded: {app.continuous_strike_degrees:g} deg', flush=True)
    if getattr(app, 'hybrid_stopping', False):
        if (s.request_id >= app.hybrid_stop_request and not s.swing and s.ready
                and s.sample is not None and now-s.sample.at <= .020 and snare.finished(app)):
            close(app)
            if getattr(app, 'single_run_mode', False):
                begin_center_return(app)
                return
            app.hybrid_restoring = True
            app.hybrid_csp_at = app.bus.restore_right_joint7_csp(float(app.hybrid_anchor[6]))
            app.hybrid_restore_deadline = time.monotonic()+2.
            app.hybrid_last_enable = time.monotonic()
            app.phase = RESTORING
            app.status.set('Hybrid returned and settled; confirming position mode before centering')
        return
    if app.strike_active:
        sync_search(app, s)
        if s.count < app.hybrid_expected_count:
            return
        if s.phase in ('catch', 'withdrawal', 'settling'):
            app.phase = 'STRIKE RETURNING TO CYMBAL POSE'
        if s.completed > app.hybrid_seen_completed and s.returned_at is not None:
            app.hybrid_seen_completed = s.completed
            app.phase = 'STRIKE RETURNING TO CYMBAL POSE'
            print(f'HYBRID search −{app._current_strike_degrees()}°: '
                  f'measured peak {math.degrees(s.peak_drop):.3f}°; returned and settled', flush=True)
            app.complete_stage(s.returned_at)
    elif app.continuous_strike_active:
        if getattr(app, 'sync_calibrating', False):
            if getattr(app, 'individual_sync', None) is not None:
                return  # Independent single-hit runtime owns the staged probes.
            try:
                tick_sync_calibration(app, s, now)
            except Exception as exc:
                request_stop(app, 'Timing calibration: '+str(exc))
            return
        sync = getattr(app, 'hihat_sync', None)
        if sync is not None and sync.active:
            try:
                sync.observe(s, now)
            except Exception as exc:
                request_stop(app, 'Hi-hat synchronization: '+str(exc))
                return
        app.continuous_strike_count = s.count
        app.phase = (CONTINUOUS_WAIT_PHASE if s.phase == 'hold' else
                     CONTINUOUS_OUT_PHASE if s.phase in ('drive', 'coast') else
                     CONTINUOUS_RETURN_PHASE)
        if s.main_count > app.hybrid_main_count:
            if s.main_count != app.hybrid_main_count+1 or now-s.main_at > .080:
                request_stop(app, 'Hi-hat deadline missed; refusing a catch-up burst')
                return
            app.hybrid_main_count = s.main_count
            app.continuous_hihat_pending = True
            app.continuous_current_event_at = s.main_at
            app.continuous_current_swing_label = s.label
            if sync is None:
                app._send_pending_hihat(now)
            else:
                app.continuous_hihat_pending = False
        if s.bottoms > app.hybrid_seen_bottoms:
            app.hybrid_seen_bottoms = s.bottoms
            print(f'HYBRID swing {s.count} ({s.label}): target {app.continuous_strike_degrees:g}°; '
                  f'arrival error {s.last_lateness*1000:+.1f} ms; '
                  f'partial returns {s.partial_returns}', flush=True)
