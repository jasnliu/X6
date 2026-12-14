"""Hardware beat's hybrid controller. No hardware or file I/O at import time.

The method, tuned parameters, catch curve, settling window and torque limiter
are the experiment's actual implementations. Swing adds a release scheduler
and a smoothly braked partial rebound for short pairs; another stroke requires
4 degrees of encoder clearance above the selected low target.
The fixed camera anchor and selected absolute bottom never move between hits.
"""
from dataclasses import dataclass, replace
from collections import deque
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import queue
import socket
import time

from .tempo import MAX_BPM, SYNC_PERIOD
from .mit_strike import (Command, Joint7Channel, Joint7Session, Joint7Worker,
                         Status, StrikeSettings)
from strike_lab.config import Limits, Rules, StrikeGoal
from strike_lab.engine import StableWindow, limit_command
from strike_lab.curves import Quintic
from strike_lab.methods.hybrid import DEFINITION


TUNING_PATH = Path(__file__).resolve().parents[1] / 'config/experiment_hardware_tuned.json'
MIN_REBOUND = math.radians(4.)
MAX_EVENT_LATENESS = .080


def load_tuning(path=TUNING_PATH):
    config = json.loads(Path(path).read_text())
    return (DEFINITION.parameters(config.get('parameters', {}).get('hybrid')),
            Rules(**config.get('rules', {})), Limits(**config.get('limits', {})))


@dataclass(frozen=True)
class HybridStatus(Status):
    request_id: int = 0
    at: float = 0.
    released_at: float | None = None
    returned_at: float | None = None
    bottom_at: float | None = None
    scheduled_at: float | None = None
    count: int = 0
    bottoms: int = 0
    label: str = ''
    main_beat: bool = False
    swing: bool = False
    calibrating: bool = False
    partial_returns: int = 0
    # Durable sequence numbers let the GUI detect a missed hi-hat event.
    main_count: int = 0
    main_at: float | None = None
    last_peak: float = 0.
    last_lateness: float = 0.
    closed_count: int = 0
    closed_peak: float = 0.
    closed_label: str = ''
    timing_inertia: float = 0.
    command_sent_at: float | None = None
    release_prediction: float | None = None


class HybridController:
    """Pure feedback-driven search/swing state machine, ticked by the worker."""

    def __init__(self, anchor, lower, upper, parameters, rules, limits, bias=0.):
        self.anchor, self.lower, self.upper = float(anchor), float(lower), float(upper)
        if not self.lower <= self.anchor <= self.upper:
            raise ValueError('Hybrid anchor is outside the validated J7 corridor')
        self.parameters = DEFINITION.parameters(parameters)
        self.rules, self.limits, self.bias = rules, limits, bias
        self.window = StableWindow(anchor, rules)
        self.method = None
        self.status = HybridStatus()
        self.last_sample_at = None
        self.amount = None
        self.events = ()
        self.event_index = 0
        self.next_event_at = None
        self.marked_bottom = False
        self.main_reported = False
        self.search_pending = None
        self.swing_pending = None
        self.wait_started = None
        # Scheduling-only identification. The experiment's method parameters
        # and commanded impulse/catch/return remain byte-for-byte unchanged.
        self.timing_inertia = self.parameters['inertia']
        self.coast_samples = deque()
        self.short_return = False
        self.partial_curve = self.finish_curve = None
        self.finish_after_partial = False
        self.sequence_remaining = None  # Only explicitly requested finite collections.
        self.timing_release_at = None

    def validate_depth(self, amount):
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError('Hybrid depth must be finite and positive')
        # lower/upper already intersect the URDF and safe-zone path. Do not
        # reparse the URDF (filesystem I/O) during a partial-return release.
        StrikeGoal(math.degrees(amount)).validate(self.rules, self.limits)
        if self.anchor-amount < self.lower:
            raise ValueError('Hybrid depth exceeds the validated J7 path')

    def request_search(self, amount):
        self.validate_depth(amount)
        if self.method or self.search_pending is not None or self.status.swing:
            raise ValueError('Hybrid search is already active')
        self.search_pending = amount

    def request_timing_hit(self, amount, release_at):
        """One full, unchanged playback stroke at an absolute release time."""
        self.validate_depth(amount)
        if (not math.isfinite(release_at) or not self.status.ready or self.method
                or self.search_pending is not None or self.status.swing
                or self.timing_release_at is not None):
            raise ValueError('Individual ride probe requires a settled idle owner and finite deadline')
        self.amount = amount
        self.timing_release_at = release_at

    def request_clocked_swing(self, amount, events, epoch, advance):
        """Use a future computer SOUND epoch, retaining dynamic release prediction.

        advance = measured release-to-sound delay minus the existing predicted
        release-to-bottom lead at verification. Shift bottom deadlines by that
        acoustic residual; preserve momentum-aware partial-return scheduling.
        """
        if not all(math.isfinite(x) for x in (epoch, advance)) or abs(advance) > .8:
            raise ValueError('Invalid calibrated ride clock')
        self.request_swing(amount, events)
        self.swing_pending = None
        self.amount = amount
        self.next_event_at = epoch - events[-1][2] - advance  # Existing pickup.

    def request_sequence(self, amount, times):
        """Finite absolute bottom deadlines, using the unchanged swing stroke.

        No pickup, no catch-up, no new gains/corridor or release law. The final
        release cancels the schedule inside the motor process, not the GUI.
        """
        from bass_collection.generated_plan import validate_times
        times = validate_times(times)
        intervals = tuple(b-a for a,b in zip(times, times[1:])) + (.75,)
        self.request_swing(amount, tuple(('collection', True, d) for d in intervals))
        self.swing_pending = None
        self.amount = amount
        self.event_index = 0
        self.next_event_at = times[0]
        self.sequence_remaining = len(times)

    def request_swing(self, amount, events):
        self.validate_depth(amount)
        if (not self.status.ready or self.method or self.search_pending is not None
                or self.timing_release_at is not None or self.status.swing):
            raise ValueError('Hybrid swing must start at the settled search anchor')
        # Accept the UI tempo range; this changes only grid validation.
        # Rebound, stroke duration, feedback and lateness checks remain intact.
        if not events or any(not math.isfinite(e[2]) or e[2] < 20.0/MAX_BPM-1e-9 for e in events):
            raise ValueError('Invalid hybrid swing grid')
        self.events = tuple(events)
        self.event_index = len(events)-1  # Opening pickup, as in the powered beat.
        self.next_event_at = None
        self.swing_pending = amount
        self.status = replace(self.status, swing=True, calibrating=False, count=0, bottoms=0,
                              main_count=0, main_at=None, partial_returns=0,
                              closed_count=0, closed_peak=0., closed_label='')

    def request_calibration(self, amount, epoch):
        """Straight 80 BPM grid with a shared first deadline, not a pickup.

        Uses the identical strike/catch/full return and all existing limits.
        Neither the ride anchor nor any motion parameter is retuned here.
        """
        if not math.isfinite(epoch):
            raise ValueError('Invalid synchronization calibration epoch')
        self.request_swing(amount, (('sync pair', True, SYNC_PERIOD),))
        self.swing_pending = None
        self.amount = amount
        self.event_index = 0
        self.next_event_at = epoch
        self.status = replace(self.status, calibrating=True)

    def stop_swing(self):
        """Cancel future releases, never interrupt the current catch/return."""
        self.search_pending = self.swing_pending = None
        self.timing_release_at = None
        self.sequence_remaining = None
        self.finish_after_partial = self.partial_curve is not None and self.method is not None
        # Complete the short rebound's braking first. Joining an arbitrary
        # high-acceleration intermediate state straight to the anchor can make
        # a quintic overshoot it; the partial endpoint has exactly zero v/a.
        if not self.finish_after_partial:
            self.short_return = False
        self.status = replace(self.status, swing=False)

    def hold(self, sample, dt):
        # Identical to Engine.hold: bias adapts only at rest, frozen in a stroke.
        if abs(sample.velocity) < .2 and abs(self.anchor-sample.position) < .05:
            self.bias = max(-2., min(2., self.bias+60*(self.anchor-sample.position)*min(.02, dt)))
        return Command(self.anchor, 0, 40, 1.8, self.bias)

    def arrival_seconds(self, sample, now):
        """Predict hybrid release-to-bottom, including current upward momentum.

        Uses the configured load/inertia and damped impulse, not CSP speed.
        This model schedules releases only; real feedback always controls the
        unchanged experiment catch. It is not a physical timing guarantee.
        """
        p = self.parameters
        x, v = self.anchor-sample.position, -sample.velocity
        dt = .002
        load = p['load_torque'] or self.bias*p['bias_scale']
        for step in range(400):
            t = step*dt
            pulse = math.sin(math.pi*t/p['kick_time'])**2 if t < p['kick_time'] else 0.
            acceleration = (load+p['kick_torque']*pulse-(p['friction']+p['fall_kd'])*v)/self.timing_inertia
            nv = v+acceleration*dt
            x += (v+nv)*.5*dt
            v = nv
            speed = max(0., v)
            catch_time = max(.004, 1.5*speed/p['brake'])
            depth = x+speed*(max(0., now-sample.at)+p['latency']+.002)
            base = depth+.5*speed*catch_time
            join = min(1.5*speed/catch_time, p['join_shape']*max(0., base)/p['return_time']**2)
            if base+join*catch_time**2/12 >= self.amount:
                return t+dt+catch_time
        raise RuntimeError('Hybrid arrival prediction exceeded 0.8 seconds')

    def observe_timing(self, sample):
        """Identify effective coast inertia from a 20 ms velocity slope.

        Only use free coast well before contact/catch. This compensates for
        a mounted stick/load differing from the nominal simulated plant;
        it changes release lead time, never torque, gains, or motion limits.
        """
        if (self.method is None or self.status.phase != 'coast'
                or self.anchor-sample.position > self.amount-math.radians(2.)):
            self.coast_samples.clear()
            return
        self.coast_samples.append(sample)
        while self.coast_samples and sample.at-self.coast_samples[0].at > .035:
            self.coast_samples.popleft()
        first = self.coast_samples[0]
        dt = sample.at-first.at
        if dt < .020:
            return
        accel = (first.velocity-sample.velocity)/dt
        velocity = -.5*(sample.velocity+first.velocity)
        p = self.parameters
        force = (p['load_torque'] or self.bias*p['bias_scale'])-(p['friction']+p['fall_kd'])*velocity
        if 5. < accel < 200. and force > .05:
            estimate = force/accel
            if .5*p['inertia'] <= estimate <= 4*p['inertia']:
                self.timing_inertia = .9*self.timing_inertia+.1*estimate

    def _release(self, amount, sample, now, swing=False):
        self.validate_depth(amount)
        partial = self.method is not None
        self._finalize_measurement()
        self.amount = amount
        self.partial_curve = self.finish_curve = None
        self.finish_after_partial = False
        self.short_return = bool(swing and self.events[self.event_index][2] <= .200001)
        self.method = DEFINITION.create(self.anchor, self.bias, self.parameters, target=amount)
        self.method.start(now, list(self.window.samples))
        self.window = StableWindow(self.anchor, self.rules)
        self.marked_bottom = self.main_reported = False
        label, main, scheduled = '', False, None
        if swing:
            label, main, _ = self.events[self.event_index]
            if self.status.count == 0 and not self.status.calibrating:
                label = 'pickup (extra before beat 1)'
            scheduled = self.next_event_at
        self.status = replace(self.status, phase='drive', ready=False,
                              released_at=now, returned_at=None, peak_drop=0.,
                              command_sent_at=None, release_prediction=None,
                              count=self.status.count+1, label=label, main_beat=main,
                              scheduled_at=scheduled,
                              partial_returns=self.status.partial_returns+int(partial))
        self.wait_started = None

        if self.sequence_remaining is not None:
            self.sequence_remaining -= 1
            if self.sequence_remaining == 0:
                self.stop_swing()  # Current catch/full return still completes.

    def _finalize_measurement(self):
        s = self.status
        if s.count > s.closed_count:
            self.status = replace(s, closed_count=s.count, closed_peak=s.peak_drop,
                                  closed_label=s.label)

    def update(self, sample, now):
        l, s = self.limits, self.status
        moving = self.method is not None
        max_age = l.feedback_timeout if moving else .25
        if (sample is None or not all(math.isfinite(v) for v in
                (sample.position, sample.velocity, sample.torque, sample.at))
                or sample.state != 2 or not -.001 <= now-sample.at <= max_age):
            raise RuntimeError('Hybrid feedback stale, invalid, or J7 not running')
        if not self.lower <= sample.position <= self.upper:
            raise RuntimeError('Hybrid measured J7 left the validated corridor')
        if abs(sample.velocity) > l.velocity*1.25:
            raise RuntimeError('Hybrid measured speed exceeds experiment limit')
        if not moving and now-sample.at > l.feedback_timeout:
            self.window = StableWindow(self.anchor, self.rules)
            self.status = replace(s, at=now, sample=sample, ready=False)
            return Command(self.anchor, 0, 40, 1.8, self.bias)
        dt = 1/l.hz if self.last_sample_at is None else max(0., sample.at-self.last_sample_at)
        self.last_sample_at = sample.at
        self.observe_timing(sample)
        # Match the experiment's pre-release priming rule, not merely the
        # looser in-motion abort age. The worker switches to 500 Hz to prime.
        release_fresh = now-sample.at <= min(.006, self.rules.maximum_feedback_gap/2)
        if not moving:
            self.window.add(sample)
            self.status = replace(s, ready=self.window.ready)
            if self.window.ready:
                self.wait_started = None
                if self.search_pending is not None and release_fresh:
                    amount, self.search_pending = self.search_pending, None
                    self._release(amount, sample, now)
                elif self.swing_pending is not None and release_fresh:
                    amount, self.swing_pending = self.swing_pending, None
                    self._release(amount, sample, now, True)
            else:
                if self.wait_started is None:
                    self.wait_started = now
                if now-self.wait_started > 3.:
                    raise RuntimeError('Hybrid anchor did not settle')

        if self.timing_release_at is not None and now >= self.timing_release_at:
            from .individual_sync import SEND_TOLERANCE
            if now-self.timing_release_at > SEND_TOLERANCE:
                raise RuntimeError('Individual ride release missed deadline; no catch-up')
            if self.method is None and self.status.ready and release_fresh:
                prediction = self.arrival_seconds(sample, now)
                self.timing_release_at = None
                self._release(self.amount, sample, now)
                self.status = replace(self.status, release_prediction=prediction)

        # A return may be truncated only AFTER its bottom and real 4-degree
        # rebound; never cut off a descent/catch or rebase the fixed anchor.
        if (self.status.swing and self.next_event_at is not None
                and (self.method is None or self.marked_bottom)):
            rebound = sample.position-(self.anchor-self.amount)
            remaining = self.next_event_at-now
            if remaining < -MAX_EVENT_LATENESS:
                raise RuntimeError('Hybrid missed swing deadline; no catch-up burst')
            calibration_ready = (not self.status.calibrating
                                 or (self.method is None and self.status.ready))
            if (release_fresh and calibration_ready and rebound >= MIN_REBOUND
                    and remaining <= self.arrival_seconds(sample, now)):
                self._release(self.amount, sample, now, True)

        method = self.method
        if method is None:
            command = self.hold(sample, dt)
            phase = 'hold'
        else:
            if now-method.started > l.trial_timeout:
                raise RuntimeError('Hybrid strike/return timeout')
            command = method.update(sample, now)
            phase = method.phase
            if self.finish_curve is not None:
                elapsed = now-self.finish_started
                method.done = elapsed >= self.finish_curve.duration
                phase = 'settling' if method.done else 'withdrawal'
                command = method.hold() if method.done else method.tracking(self.finish_curve.at(elapsed))
            elif (self.short_return and method.catch is not None
                    and now >= method.catch_at+method.catch.catch_time):
                # A full-anchor return builds too much upward momentum for a
                # 200 ms pair. Plan the partial return itself, rather than
                # cutting a fast full return only after it already accelerated.
                # Reuse the experiment's C2 quintic and tracking gains. Search,
                # impulse, predictive catch and all longer returns are unchanged.
                if self.partial_curve is None:
                    rebound = min(self.amount, MIN_REBOUND+math.radians(.4))
                    self.partial_curve = Quintic(method.catch.low, 0., -method.catch.join,
                        method.catch.low-rebound, 0., 0., .110)
                elapsed = now-method.catch_at-method.catch.catch_time
                command = method.tracking(self.partial_curve.at(elapsed))
                method.done = False
                phase = 'withdrawal'
                if self.finish_after_partial and elapsed >= self.partial_curve.duration:
                    endpoint = self.partial_curve.at(self.partial_curve.duration)[0]
                    self.finish_curve = Quintic(endpoint, 0., 0., 0., 0., 0., self.parameters['return_time'])
                    self.finish_started = now
                    self.short_return = False
            self.status = replace(self.status, peak_drop=max(self.status.peak_drop, self.anchor-sample.position))
            if (method.catch is not None and not self.marked_bottom
                    and now >= method.catch_at+method.catch.catch_time):
                self.marked_bottom = True
                scheduled = self.status.scheduled_at
                lateness = 0. if scheduled is None else now-scheduled
                self.status = replace(self.status, bottoms=self.status.bottoms+1,
                                      bottom_at=now, last_lateness=lateness)
                if self.status.swing:
                    if abs(lateness) > MAX_EVENT_LATENESS:
                        raise RuntimeError('Hybrid target arrival missed swing grid')
                    event_at = now if scheduled is None else scheduled
                    self.next_event_at = event_at+self.events[self.event_index][2]
                    self.event_index = (self.event_index+1) % len(self.events)
            if (self.status.swing and self.status.main_beat and not self.main_reported
                    and self.status.scheduled_at is not None and now >= self.status.scheduled_at):
                self.main_reported = True
                self.status = replace(self.status, main_count=self.status.main_count+1,
                                      main_at=self.status.scheduled_at)
            if method.done:
                # Clear pre-bottom/return history; require a new settled window.
                if phase != self.status.phase or self.status.phase != 'settling':
                    self.window = StableWindow(self.anchor, self.rules)
                self.window.add(sample)
                command = self.hold(sample, dt)
                if self.window.ready:
                    self.method = None
                    phase = 'hold'
                    self._finalize_measurement()
                    self.status = replace(self.status, ready=True, completed=self.status.completed+1,
                                          returned_at=now, last_peak=self.status.peak_drop)
        self.status = replace(self.status, phase=phase, at=now, sample=sample,
                              timing_inertia=self.timing_inertia)
        return command


def _run_hybrid(interface, anchor, lower, upper, parameters, rules, limits,
                requests, stop, heartbeat, sender, channel_factory, motor=7, sign=1.0, snare_clock=None,
                path_hold=None, path_goal=None, recovery_bounds=None, parent_handles_interrupt=False):
    """Only process allowed to command J7 (or, for the left arm, J6) while the
    hybrid session is alive. `anchor`/`lower`/`upper` are already in this
    session's internal strike convention (see Command.frame()'s docstring);
    HybridController's math is unchanged either way. `motor`/`sign` are used
    only where a raw Command/frame actually reaches the wire."""
    if parent_handles_interrupt:
        import signal
        signal.signal(signal.SIGINT,signal.SIG_IGN)
    channel = None
    controller = HybridController(anchor, lower, upper, parameters, rules, limits)
    last_publish = last_send = None
    last_torque = 0.

    def publish(status, force=False):
        nonlocal last_publish
        now = time.monotonic()
        if not force and last_publish is not None and now-last_publish < .005:
            return
        try:
            sender.send(pickle.dumps(status))
        except BlockingIOError:
            pass
        last_publish = now

    try:
        channel = channel_factory(interface)
        helper = Joint7Worker(interface, anchor, lower, upper, StrikeSettings(),
                              requests, stop, lambda s: publish(HybridStatus(
                                  phase=s.phase, sample=s.sample, at=time.monotonic()), True),
                              motor=motor, sign=sign)
        helper._prepare(channel)
        controller.bias = helper.controller.bias
        last_torque = controller.bias
        last_send = helper.last_command_at
        deadline = time.monotonic()
        held_path = None
        while not stop.is_set():
            channel.receive()
            now = time.monotonic()
            if now < deadline:
                channel.wait(deadline-now)
                continue
            if now-heartbeat.value > .5:
                raise RuntimeError('Hybrid GUI heartbeat lost')
            if path_hold is not None and path_hold.is_set():
                from .generated_worker_hold import PoweredPathHold
                if not math.isfinite(path_goal.value):
                    path_goal.value=channel.sample.position;held_path=None
                if held_path is None:
                    held_path=PoweredPathHold(channel.sample,now,controller.bias)
                lo,hi=recovery_bounds
                if stop.is_set():break
                if not held_path.send(channel.send,channel.sample,now,path_goal.value,lo,hi,motor,sign):
                    time.sleep(.00025);deadline=time.monotonic();continue
                last_send=time.monotonic()
                controller.status=replace(controller.status,phase='generated powered hold/return',ready=True,
                    swing=False,calibrating=False,sample=channel.sample,at=now)
                publish(controller.status)
                deadline=now+.01
                continue  # Latched: queued strikes can NEVER restart after Hold.
            if now-last_send > (limits.control_timeout if controller.method else .25):
                raise RuntimeError('Hybrid control deadline missed')
            try:
                request = requests.get_nowait()
            except queue.Empty:
                request = None
            if request:
                request_id, action, *args = request
                if action == 'search':
                    controller.request_search(*args)
                elif action == 'swing':
                    controller.request_swing(*args)
                elif action == 'calibrate':
                    controller.request_calibration(*args)
                elif action == 'sequence':
                    controller.request_sequence(*args)
                elif action == 'timing_hit':
                    controller.request_timing_hit(*args)
                elif action == 'clocked_swing':
                    controller.request_clocked_swing(*args)
                elif action == 'finish':
                    controller.stop_swing()
                else:
                    raise ValueError('Unknown hybrid request')
                controller.status = replace(controller.status, request_id=request_id)
            sample = channel.sample
            command = controller.update(sample, now)
            # Publish the EXISTING ride grid, not a second clock or GUI beat
            # count. Snare can lead beat 1 by its exact reference descent time.
            if (snare_clock is not None and controller.status.swing and not controller.status.calibrating
                    and controller.sequence_remaining is None):
                with snare_clock.get_lock():
                    if (snare_clock[2] and not snare_clock[0]
                            and controller.status.bottoms == 1
                            and controller.status.bottom_at is not None):
                        snare_clock[0] = controller.status.bottom_at + snare_clock[1]/3.
            before = time.monotonic()
            if (before-sample.at > limits.feedback_timeout or
                    before-last_send > limits.control_timeout) and controller.method:
                raise RuntimeError('Hybrid tick expired before send')
            command, torque, _ = limit_command(command, sample, before, anchor, limits, last_send, last_torque)
            if not lower <= command.position <= upper:
                raise RuntimeError('Hybrid command exceeds validated corridor')
            if stop.is_set():
                break
            channel.send(command.frame(motor, sign))
            last_send, last_torque = time.monotonic(), torque
            if controller.status.released_at is not None and controller.status.command_sent_at is None:
                controller.status = replace(controller.status, command_sent_at=last_send)
            publish(controller.status)
            priming = (controller.search_pending is not None or controller.swing_pending is not None
                       or controller.timing_release_at is not None)
            period = 1/(limits.hz if controller.method or controller.status.swing or priming else 100.)
            deadline = max(deadline+period, last_send+period if deadline+period <= last_send else 0.)
    except InterruptedError:
        pass
    except Exception as exc:
        publish(replace(controller.status, phase='fault', ready=False, error=str(exc), at=time.monotonic()), True)
        # Stop following obsolete trajectories. Retain a current-pose
        # hold for the GUI's explicit fault handling; never auto-retry a strike.
        if channel is not None and channel.sample is not None and not stop.is_set():
            try:
                if path_hold is not None and path_hold.is_set():
                    q=channel.sample.position
                    if not recovery_bounds[0]<=q<=recovery_bounds[1]:
                        raise RuntimeError('Recovery feedback outside joint bounds; no clipped hold')
                else:q = min(upper, max(lower, channel.sample.position))
                channel.send(Command(q, 0, 40, 1.8, max(-2., min(2., controller.bias))).frame(motor, sign))
            except Exception:
                pass
    finally:
        if channel is not None:
            channel.close()
        sender.close()


class HybridSession(Joint7Session):
    """Reuse the established joined ownership/IPC lifecycle, not its strategy."""

    def __init__(self, bus, anchor, lower, upper, tuning=None, channel_factory=Joint7Channel,
                 motor=7, sign=1.0, snare_clock=None, recovery_bounds=None):
        """`anchor`/`lower`/`upper` are already in this session's internal
        strike convention — see Command.frame()'s docstring in mit_strike.py.
        Defaults (motor=7, sign=1.0) reproduce the original right-J7-only
        ride-cymbal behavior exactly; a left-arm snare session passes
        motor=6, sign=-1.0 (and a bus with control_side='left')."""
        if motor not in (6, 7):
            raise ValueError('Hybrid strike is J6/J7-only')
        if (os.environ.get('STRIKE_LAB_OFFLINE_ONLY') == '1'
                and isinstance(channel_factory, type) and issubclass(channel_factory, Joint7Channel)):
            raise RuntimeError('Physical hybrid transport forbidden in offline tests')
        self.session_attr = f'{bus.control_side}_joint{motor}_session'
        if (bus.control_side not in ('left', 'right') or not bus.active
                or getattr(bus, self.session_attr, None) is not None):
            raise RuntimeError('Hybrid requires an active, unowned J6/J7 on its own side')
        parameters, rules, limits = tuning or load_tuning()
        self.controller = HybridController(anchor, lower, upper, parameters, rules, limits)
        self.bus = bus
        self.lower, self.upper = lower, upper
        self.closed = False
        self.request_id = 0
        ctx = multiprocessing.get_context('spawn')
        self.requests = ctx.Queue(maxsize=4)
        self.stop_event = ctx.Event()
        self.path_hold = ctx.Event()
        self.path_target = ctx.Value('d',anchor)
        self.recovery_bounds = tuple(recovery_bounds or (lower,upper))
        if not self.recovery_bounds[0]<=lower<=upper<=self.recovery_bounds[1]:
            raise ValueError('Recovery bounds must contain the checked strike corridor')
        self.heartbeat = ctx.Value('d', time.monotonic())
        self.receiver, sender = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.receiver.setblocking(False)
        sender.setblocking(False)
        self._status = HybridStatus()
        self.process = ctx.Process(target=_run_hybrid, name='j7-hybrid-beat', args=(
            bus.sockets[bus.control_side].getsockname()[0], anchor, lower, upper, parameters,
            rules, limits, self.requests, self.stop_event, self.heartbeat, sender, channel_factory,
            motor, sign, snare_clock,self.path_hold,self.path_target,self.recovery_bounds,recovery_bounds is not None))
        setattr(bus, self.session_attr, self)
        try:
            self.process.start()
        except Exception:
            setattr(bus, self.session_attr, None)
            self.receiver.close()
            self.requests.close()
            raise
        finally:
            sender.close()

    @property
    def status(self):
        self.heartbeat.value = time.monotonic()
        return super().status

    def request(self, action, *args):
        if getattr(self,'path_hold',None) is not None and self.path_hold.is_set():raise RuntimeError('Hold latched; no further strikes in this session')
        if self.closed:
            raise RuntimeError('Hybrid session is closed')
        if action in ('search', 'swing', 'calibrate', 'sequence', 'timing_hit', 'clocked_swing'):
            self.controller.validate_depth(args[0])
        if action == 'sequence':
            from bass_collection.generated_plan import validate_times
            validate_times(args[1])
        try:
            self.request_id += 1
            self.requests.put_nowait((self.request_id, action, *args))
        except queue.Full:
            raise RuntimeError('Hybrid request queue full; no retry') from None
        return self.request_id

    def emergency_hold(self, displayed_position=None):
        # IPC request, never a motor target: freeze the WORKER's newest sample
        # even when the GUI snapshot is stale. No full-stroke return on Hold.
        self.path_target.value=float('nan') if displayed_position is None else float(displayed_position)
        self.path_hold.set()

    @property
    def hold_position(self):
        value=self.path_target.value
        return value if math.isfinite(value) else None

    def path_goal(self, displayed_position):
        if not self.path_hold.is_set():raise RuntimeError('Strike worker still owns J7; Hold before return')
        value=float(displayed_position)
        if not self.recovery_bounds[0]<=value<=self.recovery_bounds[1]:raise ValueError('J7 return goal outside bounds')
        self.path_target.value=value
