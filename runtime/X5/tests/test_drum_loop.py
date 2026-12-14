"""Software only. No ports, robot, actual speaker, or microphone."""
from dataclasses import replace
from itertools import islice
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from camera_playback.drum_loop import (
    BASS, BEATS, PPQ, SNAPS, SNARE, DrumLoop, Hit, SnareLoopGrid, parse_swing,
)
from camera_playback.drum_preview import blocks, load_kit, RATE
from camera_playback.individual_sync import IndividualCalibration, loop_batches
from camera_playback.individual_sync_runtime import IndividualSyncRuntime
from camera_playback.tempo import swing_events
from camera_playback.snare_beat import SnareController, minimum_hit_spacing
from camera_playback.mit_strike import Sample
from snare_lab.config import left_joint_limits
from snare_lab.motion import build_method
from snare_lab.runner import load_left_tuning


def test_required_snap_and_fl3_keys():
    assert (BASS, SNARE) == (49, 51)
    assert len(SNAPS) == 11 and min(SNAPS.values()) > 0
    for snap, step in SNAPS.items():
        for tick in range(0, BEATS * PPQ, step):
            Hit(BASS, tick, snap.endswith(' T'))
    for args in [(50, 0), (48, 0), (SNARE, -3), (BASS, 32*24), (BASS, 2),
                 (SNARE, 3, True), (SNARE, 1.5)]:
        with pytest.raises(ValueError):
            Hit(*args)


@pytest.mark.parametrize('text', ['66.67%', '2:1', '66.67'])
def test_triplet_default(text):
    assert parse_swing(text) == 2/3


@pytest.mark.parametrize('text', ['1:0', 'nan', '-2:-1', '0', '76%', '1:2', ''])
def test_bad_ratios(text):
    with pytest.raises(ValueError):
        parse_swing(text)


def test_common_clock_changes_only_swung_subdivisions():
    loop = DrumLoop('110', parse_swing('3:2'),
                    [Hit(BASS, 36), Hit(SNARE, 36), Hit(SNARE, 66), Hit(BASS, 80, True)])
    assert loop.beats(BASS) == pytest.approx([1.6, 3+1/3])
    assert loop.beats(SNARE) == pytest.approx([1.6, 2.8])
    assert replace(loop, swing=.5).beats(BASS) == pytest.approx([1.5, 3+1/3])
    ride = swing_events(loop.bpm, loop.swing)
    np.testing.assert_allclose(np.cumsum([e[2] for e in ride])/loop.period, [1, 1.6, 2, 3, 3.6, 4])
    assert 'Ride' in replace(loop, bpm=120, swing=.75).conflicts()[1]
    for bpm in (0, 19.99, 120.1, float('nan')):
        with pytest.raises(ValueError):
            replace(loop, bpm=bpm)


def test_per_lane_limits_and_wrap_are_rechecked_without_mutating_draft():
    # Identical positions on two drums. At 100 BPM the 450 ms gap fits
    # the snare but not the kick; reduce tempo and both fit.
    loop = DrumLoop(100, .5, [Hit(p, t) for p in (BASS, SNARE) for t in (0, 18)])
    bad, message = loop.conflicts()
    assert {h.pitch for h in bad} == {BASS} and '500 ms' in message
    slower = replace(loop, bpm=90).checked()
    assert slower.hits == loop.hits and not slower.conflicts()[0]
    assert 'Snare' in slower.conflicts(snare_gap=.501)[1]
    wrap = replace(loop, hits=[Hit(SNARE, 0), Hit(SNARE, 31*24+12)])
    with pytest.raises(ValueError, match='8 → 1'):
        wrap.checked()
    with pytest.raises(ValueError):
        SnareLoopGrid(1., .6, wrap.beats(SNARE), .438)
    # The same swung pair gets farther apart as swing increases.
    pair = replace(loop, bpm=80, hits=[Hit(BASS, 0), Hit(BASS, 12)])
    assert pair.conflicts()[0]
    replace(pair, swing=2/3).checked()


def test_accessory_order_across_wrap_and_late_bar_hits():
    loop = DrumLoop(120, .6, [Hit(BASS, t) for t in (12, 36, 31*24+6)]).checked()
    leads = dict(hihat=.445, bass=.02)
    batches = list(islice(loop_batches(10., loop, leads), 12))
    for before, after in zip(batches, batches[1:]):
        assert len(before) <= 9 and after[0]['at'] - before[-1]['at'] >= .2
    events = [e for b in batches for e in b]
    assert all(a['at'] <= b['at'] for a, b in zip(events, events[1:]))
    events = [e for e in events if e['sound_target'] < 10 + 64*loop.period]
    for event in events:
        assert event['sound_target'] == pytest.approx(event['at'] + leads[event['instrument']])
    kicks = [e['index'] for e in events if e['command']=='K']
    assert kicks == pytest.approx([.6, 1.6, 31.3, 32.6, 33.6, 63.3])
    assert [e['command'] for e in events if e['instrument']=='hihat'] == ['O', 'B'] * 32
    # Strongly different calibration leads reverse adjacent command order.
    assert [e['index'] for e in events].index(32) < [e['index'] for e in events].index(31.3)


def test_silent_lanes_no_random_strokes_or_default_kicks():
    engine = IndividualCalibration(10., .6, snare_enabled=False, bass_enabled=False)
    assert engine.order == ('ride', 'hihat')
    batch = next(loop_batches(10., DrumLoop(), dict(hihat=.1)))
    assert {e['instrument'] for e in batch} == {'hihat'}


@pytest.mark.parametrize('pitches', [(), (BASS,), (SNARE,), (BASS, SNARE)])
def test_calibrated_handoff_and_cancel(pitches):
    loop = DrumLoop(100, .6, [Hit(p, 12) for p in pitches])
    left = Mock()
    left.template.curve.down = .147
    app = SimpleNamespace(generated_mode=True, active_loop=loop, strike_bpm=loop.bpm,
                          swing_events=swing_events(loop.bpm, loop.swing), hybrid_session=Mock(),
                          bus=SimpleNamespace(left_joint6_session=left), continuous_strike_degrees=10.,
                          status=Mock(), result_status=Mock(), _refresh_buttons=Mock())
    sync = IndividualSyncRuntime(app)
    sync.active = True
    sync.period = loop.period
    leads = dict(ride=.09, hihat=.105)
    if SNARE in pitches:
        leads.update(snare=.130)
    if BASS in pitches:
        leads.update(bass=.150)
    sync.engine = Mock(complete=True, offsets=leads, ride_prediction=.08)
    scheduler = sync.scheduler = Mock()
    sync._start_beat(100.)
    assert sync.epoch == pytest.approx(101 + .6*.4 + max(leads.values()))
    assert app.hybrid_session.request.call_args.args[2:4] == (app.swing_events, sync.epoch)
    if SNARE in pitches:
        left.start_swing.assert_called_once_with(100., .130-.147, epoch=sync.epoch)
    else:
        left.start_swing.assert_not_called()
    bass = [e for e in scheduler.submit.call_args.args[0] if e['command'] == 'K']
    assert bool(bass) == (BASS in pitches)
    if bass:
        assert bass[0]['at'] == pytest.approx(sync.epoch+.6*.6-.150)
    sync.stop()
    sync.tick()
    scheduler.close.assert_called_once()
    assert not sync.playing and not sync.active and sync.batches is None


def test_worker_passes_empty_bars_and_repeats_same_stroke_after_bar_eight():
    # A simulated ideal follower, using the unchanged tuned snare motion.
    params, rules, limits = load_left_tuning(SimpleNamespace(last_joints=[0.]*7),
                                             *left_joint_limits()[5])
    template = build_method(0., 0., params, 11., limits)
    assert .437 < minimum_hit_spacing(template, rules) <= .438
    ctrl = SnareController(template, rules, limits, -.75, .75, 0., 0.)
    loop = DrumLoop(120., .6, [Hit(SNARE, t) for t in (0, 36, 31*24)]).checked()
    q = v = 0.
    observed = []
    for i in range(8700):
        now = i*.002
        if i == 100:
            ctrl.start(1., loop.period, clocked=True, advance=.13-template.curve.down,
                       loop_beats=loop.beats(SNARE))
        cmd = ctrl.update(Sample(q, v, 0., 2, now), now, 0.)
        q, v = cmd.position, cmd.velocity
        if ctrl.status.strike_index > len(observed):
            assert ctrl.method.curve is template.curve
            observed.append((ctrl.status.measure, ctrl.status.scheduled_at, now))
    assert [bar for bar, _, _ in observed] == [1, 1, 8, 1]
    assert [t for _, t, _ in observed] == pytest.approx([1., 1.8, 16.5, 17.])
    for _, target, release in observed:
        assert release+.13 == pytest.approx(target, abs=.00201)
    ctrl.finish()
    assert ctrl.grid is None


def test_audio_clock_and_natural_tails_at_repeat():
    kit = load_kit()
    assert set(kit) == {49, 51}
    assert all(s.shape[1] == 2 and np.abs(s).max() > 9000 for s in kit.values())
    loop = DrumLoop(120, .6, [Hit(BASS, 0), Hit(SNARE, 12), Hit(SNARE, 31*24+12)])
    audio = blocks(loop, kit, frames=RATE)
    first = np.frombuffer(next(audio), '<i2').reshape(-1, 2)
    np.testing.assert_array_equal(first[:14400], kit[BASS][:14400])
    np.testing.assert_array_equal(first[14400:14400+4000],
                                  kit[BASS][14400:14400+4000]+kit[SNARE][:4000])
    repeated = np.frombuffer(next(islice(audio, 15, 16)), '<i2').reshape(-1, 2)
    np.testing.assert_array_equal(repeated[:5000], first[:5000] + kit[SNARE][9600:14600])


def test_generated_arm_freezes_only_the_snare_lane(monkeypatch):
    from camera_playback import snare_workflow

    loop = DrumLoop(100., .55, [Hit(BASS, 0), Hit(SNARE, 36), Hit(SNARE, 44*12)])
    app = SimpleNamespace(generated_mode=True, active_loop=loop, bus=Mock())
    dual = SimpleNamespace(app=app, snare_arming_at=10., snare_template=Mock(),
                           snare_tuning=(None, Mock(), Mock()),
                           g=SimpleNamespace(upper=[1.]*7, lower=[-1.]*7))
    session = Mock()
    monkeypatch.setattr(snare_workflow, 'SnareSession', session)
    monkeypatch.setattr(snare_workflow, 'session', lambda a: None)
    monkeypatch.setattr(snare_workflow.time, 'monotonic', lambda: 11.)
    assert not snare_workflow.arm(dual)
    assert session.call_args.kwargs['loop_beats'] == (1.55, 22.)
