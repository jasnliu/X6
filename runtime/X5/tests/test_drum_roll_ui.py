"""Exercise Tk bindings with a fake audio sink. Does not open the robot app."""
import os
import tkinter as tk
from unittest.mock import Mock

import pytest

from camera_playback.drum_loop import BASS, SNARE, Hit
from camera_playback.drum_roll import DrumRoll, RULER

pytestmark = pytest.mark.skipif(not os.environ.get('DISPLAY'), reason='requires Tk display')


@pytest.fixture
def roll():
    root = tk.Tk()
    root.withdraw()
    roll = DrumRoll(root, player=lambda score: Mock(epoch=None, error=None))
    root.update()  # simulate the panel having been open before opening the roll
    roll.show()
    root.update()
    yield roll
    roll.stop_preview()
    root.destroy()


def mouse(roll, beat, lane=1, event='<Button-1>'):
    canvas = roll.canvas
    x = round(roll.x(beat) - canvas.canvasx(0))
    y = round(RULER + (lane + .5) * roll.row)
    canvas.event_generate(event, x=x, y=y)
    canvas.update()


def test_edit_move_triplet_undo_and_no_bypass(roll):
    assert not roll.loop.hits and roll.snap.get() == '1/16'
    mouse(roll, .36, event='<Alt-Button-1>')
    assert roll.loop.hits == {Hit(BASS, 6)}
    mouse(roll, 1/3)
    mouse(roll, 1+2/3, 0, '<B1-Motion>')
    mouse(roll, 1+2/3, 0, '<ButtonRelease-1>')
    assert roll.loop.hits == {Hit(SNARE, 36)}
    roll.snap.set('1/8 T')
    mouse(roll, 31+1/3)
    assert roll.loop.hits == {Hit(SNARE, 36), Hit(BASS, 752, True)}
    roll.swing.set('55%')
    assert roll.loop.beats(SNARE) == (1.55,)
    assert roll.loop.beats(BASS) == (31+1/3,)
    mouse(roll, 31+1/3, event='<Button-3>')
    assert not roll.loop.beats(BASS)
    roll.back.invoke()
    assert roll.loop.beats(BASS)
    roll.clear.invoke()
    assert not roll.loop.hits


def test_preview_and_run_locks_reopen_and_fresh_instance(roll):
    mouse(roll, 0)
    mouse(roll, 0, 0)
    roll.bpm.set('90')
    saved = roll.loop
    roll.hide()
    roll.show()
    roll.window.update()
    assert roll.loop == saved
    roll.play.invoke()
    assert roll.preview and roll.locked
    mouse(roll, 1)
    roll.clear.invoke()
    assert roll.loop == saved
    roll.play.invoke()
    assert not roll.preview and not roll.locked
    roll.set_running(True)
    assert all(w.cget('state') == 'disabled' for w in
               (roll.bpm_entry, roll.swing_entry, roll.play, roll.clear, roll.back, roll.menu))
    mouse(roll, 0, event='<Button-3>')
    mouse(roll, 2)
    roll._history(False)
    assert roll.loop == saved
    roll.set_running(False)
    mouse(roll, 1)
    assert roll.loop != saved
    other = DrumRoll(roll.window)
    assert not other.loop.hits and other.loop.bpm == 100 and other.loop.swing == 2/3
    other.window.destroy()


def test_live_gap_validation(roll):
    roll.bpm.set('80')
    roll.swing.set('2:1')
    mouse(roll, 0)
    mouse(roll, 2/3)
    assert not roll.issue
    roll.bpm.set('100')
    assert 'Bass' in roll.issue and roll.bad == roll.loop.hits
    roll.bpm.set('')
    assert 'BPM' in roll.issue
    roll.bpm.set('80')
    roll.swing.set('1:1')
    assert 'Bass' in roll.issue
