"""Generated-beat adapter for isolated, single-hit acoustic calibration.

Uses the existing J7/J6 owners and the proven finite ESP writer on its existing
connection. No additional motor owner, pulse settings, controller gains, model
threshold changes, or camera/planner behavior. Imports do not access devices.
"""
import json
import math
from pathlib import Path
import time

from bass_collection.esp_sequence import ESPSequence
from .drum_loop import SNARE, BASS
from .individual_sync import (IndividualCalibration, accessory_bar, loop_batches,
                              CALIBRATION_BPM, TOLERANCE)
from . import snare_workflow


class IndividualSyncRuntime:
    def __init__(self, app, *, scheduler_factory=ESPSequence):
        self.app, self.scheduler_factory = app, scheduler_factory
        self.engine = self.scheduler = self.stream = None
        self.after_id = None
        self.active = self.playing = False
        self.last_open = None
        self.request_id = None
        self.bar = 0
        self.epoch = None
        self.batches = None

    def receivers(self):
        a = self.app
        result = dict(ride=a.audio_receiver, hihat=a.hihat_sound_monitor.receiver)
        if getattr(a, 'snare_enabled', True):
            result['snare'] = a.snare_audio_receiver
        if a.bass_drum_enabled:
            result['bass'] = a.bass_audio_receiver
        return result

    def log(self, row):
        if self.stream is not None:
            try:
                # Unbounded retries do not imply unbounded diagnostic storage.
                if self.stream.tell() > 8*1024*1024:
                    self.stream.close()
                    previous = self.path.with_suffix('.previous.jsonl')
                    self.path.replace(previous)
                    self.stream = self.path.open('w', buffering=1)
                self.stream.write(json.dumps(row, allow_nan=False)+'\n')
            except OSError:
                self.stream.close()
                self.stream = None
        if row['kind'] in ('result', 'playing', 'fault'):
            print('INDIVIDUAL SYNC: '+json.dumps(row, allow_nan=False), flush=True)

    def _message(self, message):
        self.app.status.set(message)
        self.app.result_status.set(message)

    def start(self):
        if self.active:
            raise RuntimeError('Individual timing is already active')
        a = self.app
        if getattr(a, 'generated_mode', False):
            loop = a.active_loop.checked()
            if (loop.bpm != a.strike_bpm or bool(loop.beats(BASS)) != a.bass_drum_enabled
                    or bool(loop.beats(SNARE)) != a.snare_enabled):
                raise RuntimeError('Drum loop changed after Start')
        now = time.monotonic()
        if any(r is None or not r.ready(now) for r in self.receivers().values()):
            raise RuntimeError('All selected instrument detectors must be ready for individual calibration')
        if snare_workflow.session(a) is None:
            raise RuntimeError('Left snare owner is missing')
        self.path = Path(a.session)/'individual_timing.jsonl'
        try:
            self.stream = self.path.open('a', buffering=1)
        except OSError as exc:
            print('Individual timing log unavailable: '+str(exc), flush=True)
        self.period = 60./a.strike_bpm
        self.engine = IndividualCalibration(now, self.period,
                                            bass_enabled=a.bass_drum_enabled,
                                            snare_enabled=getattr(a, 'snare_enabled', True),
                                            log=self.log)
        self.scheduler = self.scheduler_factory(a.hihat, self._accessory)
        self.active = True
        self.playing = False
        self.last_open = None
        a.sync_calibrating = True
        a.phase = 'INDIVIDUAL TIMING CALIBRATION'
        instruments = ' → '.join(name.upper() for name in self.engine.order)
        self._message(f'Individual timing: {instruments}; '
                      'one measurement then verification within ±30 ms; 90 BPM slots, unchanged strokes')
        self.after_id = a.root.after(5, self.tick)

    def feed(self, instrument, messages):
        if self.active and not self.playing:
            self.engine.feed(instrument, messages)

    def _accessory(self, kind, **row):
        self.log(dict(kind=kind, **row))
        event = row['event']
        if event['command'] == 'O':
            self.last_open = row['sent_at']
        elif not self.playing and self.engine is not None:
            self.engine.sent(event['instrument'], event.get('attempt'), row['sent_at'])

    def _states(self, now):
        right = self.app.hybrid_session.status
        left = snare_workflow.session(self.app).status
        for name, state in (('ride', right), ('snare', left)):
            if state.error or now-state.at > .150:
                raise RuntimeError(f'{name} worker unavailable during individual timing: {state.error or "stale status"}')
        return right, left

    def _recovered(self, right, left, now):
        c = self.app.hihat
        telemetry = c.telemetry
        opened = (telemetry is not None and telemetry.get('opened') == 1
                  and c.telemetry_at is not None and now-c.telemetry_at <= 1.5
                  and (self.last_open is None or c.telemetry_at >= self.last_open))
        if self.last_open is not None and not opened and now-self.last_open > 3.:
            raise RuntimeError('Hi-hat did not confirm its normal reopen; no further closure')
        return (right.ready and not right.swing and left.ready
                and not left.moving and not left.scheduled and self.scheduler.idle and opened)

    def _observe_release(self, right, left):
        attempt = self.engine.attempt
        if attempt is None or attempt.commanded is not None:
            return
        state = right if attempt.instrument == 'ride' else left if attempt.instrument == 'snare' else None
        if state is None or state.command_sent_at is None or state.released_at is None:
            return
        if state.released_at < attempt.due-.001:
            return
        if attempt.instrument == 'ride' and state.request_id < self.request_id:
            return
        self.engine.sent(attempt.instrument, attempt.number, state.command_sent_at,
                         prediction=getattr(state, 'release_prediction', None))

    def _submit(self, attempt):
        a = self.app
        if attempt.instrument == 'ride':
            self.request_id = a.hybrid_session.request('timing_hit',
                               math.radians(a.continuous_strike_degrees), attempt.due)
        elif attempt.instrument == 'snare':
            left = snare_workflow.session(a)
            # FiniteGrid names bottom times; convert the measured command lead
            # using the SAME unscaled snare reference used during playback.
            left.start_sequence([attempt.due+left.template.curve.down])
            a.bus.left_monitor = None
            a.bus.left_playback_active = True
        else:
            row = dict(instrument=attempt.instrument, attempt=attempt.number,
                       at=attempt.due, sound_target=attempt.target,
                       command='B' if attempt.instrument == 'hihat' else 'K')
            events = [row]
            if attempt.instrument == 'hihat':
                events.append(dict(row, command='O', at=attempt.due+self.period, sound_target=None))
            self.scheduler.submit(events)
        phase = 'MEASURE' if attempt.delay_used is None else 'VERIFY'
        offset = 'unknown' if attempt.delay_used is None else f'{attempt.delay_used*1000:.1f} ms'
        self._message(f'{attempt.instrument.upper()} {phase} #{attempt.number}: command lead {offset}; '
                      '±30 ms accepted · 90 BPM slots · same playback stroke · Return/Hold always available')

    def _start_beat(self, now):
        a, e = self.app, self.engine
        offsets = dict(e.offsets)
        if not e.complete or any(value is None for value in offsets.values()) or e.ride_prediction is None:
            raise RuntimeError('Cannot start beat without individually verified offsets')
        # Include pickup, all instrument leads, and IPC preparation before beat 1.
        events = a.swing_events
        self.epoch = now + 1. + events[-1][2] + max(offsets.values())
        self.bar = 0
        if getattr(a, 'generated_mode', False):
            self.batches = loop_batches(self.epoch, a.active_loop, offsets)
        # J7 keeps its existing momentum-aware scheduling and partial rebounds.
        # Convert command latency to an acoustic correction of its predicted
        # bottom, rather than applying the full latency AGAIN to an already-led hit.
        advance = offsets['ride'] - e.ride_prediction
        left = snare_workflow.session(a)
        if 'snare' in offsets:
            left.start_swing(a.strike_bpm, offsets['snare']-left.template.curve.down, epoch=self.epoch)
        a.hybrid_session.request('clocked_swing', math.radians(a.continuous_strike_degrees),
                                 events, self.epoch, advance)
        self.playing = True
        a.sync_calibrating = False
        a.hybrid_main_count = a.hybrid_seen_bottoms = a.hybrid_seen_closed = 0
        a.bus.left_monitor = None
        a.bus.left_playback_active = True
        self._schedule_next()
        self.log(dict(kind='playing', epoch=self.epoch, bpm=a.strike_bpm, offsets=offsets,
                      ride_prediction=e.ride_prediction, ride_acoustic_advance=advance,
                      tolerance=TOLERANCE, calibration_bpm=CALIBRATION_BPM))
        summary = ', '.join(f'{name} {value*1000:.1f} ms' for name, value in offsets.items())
        self._message(f'{a.strike_bpm:g} BPM BEAT — individual command leads: {summary}; '
                      'shared computer clock, offsets fixed until next calibration')
        a._refresh_buttons()

    def _schedule_next(self):
        if getattr(self.app, 'generated_mode', False):
            if self.batches is None:
                raise RuntimeError('Drum loop schedule is no longer active')
            self.scheduler.submit(next(self.batches))
            return
        events = accessory_bar(self.epoch, self.period, self.engine.offsets, self.bar,
                               bass_enabled=self.app.bass_drum_enabled)
        self.scheduler.submit(events)
        self.bar += 1

    def tick(self):
        self.after_id = None
        if not self.active:
            return
        a, now = self.app, time.monotonic()
        try:
            if not a.continuous_strike_active or a.continuous_stop_requested or not a.beat_started:
                self.stop()
                return
            self.scheduler.heartbeat = now
            if self.scheduler.error:
                raise RuntimeError(self.scheduler.error)
            right, left = self._states(now)
            if self.playing:
                if self.scheduler.idle:
                    self._schedule_next()
            else:
                if any(r is None or not r.ready(now) for r in self.receivers().values()):
                    raise RuntimeError('Instrument detector unavailable during individual calibration')
                self._observe_release(right, left)
                recovered = self._recovered(right, left, now)
                result = self.engine.evaluate(now, recovered=recovered)
                if result is not None:
                    error = result.get('error')
                    detail = '' if error is None else f', error {error*1000:+.1f} ms'
                    self._message(f'{result["instrument"].upper()}: {result["result"]}{detail}; '
                                  + ('preparing beat' if self.engine.complete else
                                     f'next: {self.engine.instrument.upper()} · ±30 ms'))
                if self.scheduler.ready and recovered:
                    if self.engine.complete:
                        self._start_beat(now)
                    else:
                        attempt = self.engine.plan(now)
                        if attempt is not None:
                            self._submit(attempt)
        except Exception as exc:
            self.log(dict(kind='fault', at=now, detail=str(exc)))
            # Generated Hold cancels both arm writers and this scheduler before
            # ESP32 release; never close a running scheduler behind its back.
            a.emergency_hold('Individual timing: '+str(exc))
            return
        if self.active:
            self.after_id = a.root.after(5, self.tick)

    def stop(self):
        self.active = False
        self.playing = False
        self.batches = None
        if self.engine is not None:
            self.engine.stop()
        if self.after_id is not None:
            self.app.root.after_cancel(self.after_id)
            self.after_id = None
        # Join before the parent sends S/close; never allow a queued late kick.
        if self.scheduler is not None:
            self.scheduler.close()
            self.scheduler = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
