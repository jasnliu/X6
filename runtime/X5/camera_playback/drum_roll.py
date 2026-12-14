"""Native two-key FL2-style editor. It owns a draft, never a motor session."""
from dataclasses import replace
import math
import time
import tkinter as tk

from .drum_loop import (BARS, BASS, BEATS, PPQ, SNAPS, SNARE, SNARE_GAP,
                        DrumLoop, Hit, beat_at, parse_swing)
from .drum_preview import Preview

BG, PANEL, LINE = '#171e21', '#20292e', '#354147'
TEXT, MUTED, MINT, GOLD, RED = '#e1e9e8', '#9aadb0', '#9bdcb5', '#efbe75', '#ff8980'
KEYS, RULER = 128, 40
LANES = (SNARE, BASS)


class DrumRoll:
    def __init__(self, root, changed=lambda: None, *, player=Preview):
        self.changed, self.player = changed, player
        self.loop = DrumLoop()
        self.snare_gap = SNARE_GAP
        self.issue = self.audio_error = ''
        self.bad = set()
        self.running = False
        self.preview = self.timer = None
        self.undo, self.redo = [], []
        self.drag = self.ghost = None
        self.zoom = 1.
        self.width, self.height = 1024, 200
        self.markers = {}
        self.points = []
        w = self.window = tk.Toplevel(root, bg=BG)
        w.withdraw()
        w.title('Piano roll  ·  MuldjordKit  —  X6')
        w.geometry(f'{min(1240, w.winfo_screenwidth()-64)}x390')
        w.minsize(880, 320)
        w.protocol('WM_DELETE_WINDOW', self.hide)
        self.bpm = tk.StringVar(w, f'{self.loop.bpm:g}')
        self.swing = tk.StringVar(w, '2:1')
        self.snap = tk.StringVar(w, '1/16')
        self._tools()
        self._grid()
        self._status()
        self.bpm.trace_add('write', self._tempo)
        self.swing.trace_add('write', self._tempo)
        self.snap.trace_add('write', self._snap)
        w.bind('<Control-z>', lambda e: self._history(False))
        w.bind('<Control-y>', lambda e: self._history(True))
        w.bind('<Control-Shift-Z>', lambda e: self._history(True))
        w.bind('<space>', self._space)
        w.bind('<Unmap>', self._unmap)
        self._refresh()

    @property
    def locked(self):
        return self.running or self.preview is not None

    def _tools(self):
        top = tk.Frame(self.window, bg=PANEL, padx=14, pady=11)
        top.pack(fill='x')
        self.play = self._button(top, '▶  Preview', self.toggle_preview, primary=True)
        self.play.configure(width=13)
        self.position = tk.Label(top, text='01 : 1', bg=PANEL, fg=GOLD,
                                 font=('Monospace', 12, 'bold'), width=7)
        self.position.pack(side='left', padx=(4, 12))
        self.bpm_entry = self._field(top, 'BPM', self.bpm, 6)
        self.swing_entry = self._field(top, 'Swing', self.swing, 8)
        self.percent = tk.Label(top, bg=PANEL, fg=MUTED, width=7)
        self.percent.pack(side='left')
        tk.Label(top, text='Snap', bg=PANEL, fg=TEXT).pack(side='left', padx=(10, 6))
        menu = self.menu = tk.OptionMenu(top, self.snap, *SNAPS)
        menu.configure(bg=LINE, fg=TEXT, activebackground='#43535a', activeforeground=TEXT,
                       relief='flat', highlightthickness=0, width=6, bd=0)
        menu['menu'].configure(bg=PANEL, fg=TEXT, activebackground=MINT, activeforeground=BG,
                               relief='flat', bd=0)
        menu.pack(side='left')
        self.clear = self._button(top, 'Clear', lambda: self._edit(frozenset()), side='right')
        self.forward = self._button(top, 'Redo', lambda: self._history(True), side='right')
        self.back = self._button(top, 'Undo', lambda: self._history(False), side='right')

        strip = tk.Frame(self.window, bg=BG, padx=16, pady=8)
        strip.pack(fill='x')
        tk.Label(strip, text='MuldjordKit', bg=BG, fg=MINT,
                 font=('Sans', 11, 'bold')).pack(side='left')
        tk.Label(strip, text='  /  8 bars   ·   4/4', bg=BG, fg=MUTED).pack(side='left')
        self.mode = tk.Label(strip, bg=BG, fg=TEXT, font=('Sans', 10, 'bold'))
        self.mode.pack(side='left', padx=24)
        self._button(strip, '+', lambda: self._zoom(2), side='right')
        self._button(strip, 'Fit', lambda: self._zoom(0), side='right')
        self._button(strip, '−', lambda: self._zoom(.5), side='right')
        tk.Label(strip, text='Zoom', bg=BG, fg=MUTED).pack(side='right', padx=6)

    @staticmethod
    def _button(parent, label, command, *, side='left', primary=False):
        button = tk.Button(parent, text=label, command=command, takefocus=False, relief='flat',
                           bd=0, highlightthickness=0, padx=10, pady=5,
                           font=('Sans', 10, 'bold' if primary else 'normal'),
                           bg=MINT if primary else LINE, fg=BG if primary else TEXT,
                           disabledforeground='#677a80', activebackground='#b2edc9', activeforeground=BG)
        button.pack(side=side, padx=2)
        return button

    @staticmethod
    def _field(parent, name, value, width):
        tk.Label(parent, text=name, bg=PANEL, fg=TEXT).pack(side='left', padx=(8, 6))
        entry = tk.Entry(parent, textvariable=value, width=width, justify='center', bd=0,
                         font=('Sans', 11, 'bold'), highlightthickness=1,
                         highlightbackground=LINE, highlightcolor=MINT, bg=BG, fg=TEXT,
                         insertbackground=TEXT, disabledbackground=BG, disabledforeground=MUTED)
        entry.pack(side='left', ipady=5)
        entry.bind('<Return>', lambda e: parent.focus_set())
        return entry

    def _grid(self):
        body = tk.Frame(self.window, bg=BG)
        body.pack(fill='both', expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        self.keys = tk.Canvas(body, bg=PANEL, width=KEYS, height=1, highlightthickness=0)
        self.keys.grid(row=0, column=0, sticky='ns')
        self.canvas = c = tk.Canvas(body, bg=BG, height=1, width=1, highlightthickness=0)
        c.grid(row=0, column=1, sticky='nsew')
        scroll = tk.Scrollbar(body, orient='horizontal', command=c.xview, width=10)
        scroll.grid(row=1, column=1, sticky='ew')
        c.configure(xscrollcommand=scroll.set)
        c.bind('<Map>', lambda e: self._draw())
        c.bind('<Configure>', lambda e: self._draw())
        c.bind('<Button-1>', self._press)
        c.bind('<B1-Motion>', self._move)
        c.bind('<ButtonRelease-1>', self._release)
        c.bind('<Button-3>', self._erase)
        c.bind('<B3-Motion>', self._erase)
        c.bind('<Motion>', self._hover)
        c.bind('<Leave>', lambda e: c.delete('hover'))
        c.bind('<Button-4>', lambda e: c.xview_scroll(-1, 'units'))
        c.bind('<Button-5>', lambda e: c.xview_scroll(1, 'units'))
        c.bind('<Control-Button-4>', lambda e: self._zoom(2))
        c.bind('<Control-Button-5>', lambda e: self._zoom(.5))

    def _status(self):
        bar = tk.Frame(self.window, bg=PANEL, padx=14, pady=9)
        bar.pack(fill='x', side='bottom')
        self.status = tk.Label(bar, anchor='w', bg=PANEL, fg=MUTED, font=('Sans', 10))
        self.status.pack(side='left', fill='x', expand=True)
        self.counts = tk.Label(bar, bg=PANEL, fg=TEXT, font=('Sans', 10, 'bold'))
        self.counts.pack(side='right')

    def show(self):
        self.window.deiconify()
        self.window.lift()
        self.canvas.focus_set()
        self._draw()

    def hide(self):
        self.stop_preview()
        self._cancel_drag()
        self.window.withdraw()

    def _unmap(self, event):
        if event.widget is self.window:
            self._cancel_drag()

    def _space(self, event):
        if event.widget not in (self.bpm_entry, self.swing_entry, self.menu):
            self.toggle_preview()
            return 'break'

    def _tempo(self, *_):
        if not self.locked:
            self._refresh()

    def _snap(self, *_):
        self._cancel_drag()
        self._draw()

    def set_snare_gap(self, minimum):
        self.snare_gap = max(SNARE_GAP, minimum)
        self._refresh()

    def _refresh(self):
        self.audio_error = ''
        try:
            self.loop = replace(self.loop, bpm=self.bpm.get(), swing=parse_swing(self.swing.get()))
            self.clock_valid = True
            self.bad, self.issue = self.loop.conflicts(self.snare_gap)
        except ValueError as exc:
            self.clock_valid = False
            self.bad, self.issue = set(), str(exc)
        self._controls()
        self._draw()
        self.changed()

    def _controls(self):
        editable = 'disabled' if self.locked else 'normal'
        for widget in (self.bpm_entry, self.swing_entry, self.menu):
            widget.configure(state=editable)
        self.clear.configure(state=editable if self.loop.hits else 'disabled')
        self.back.configure(state=editable if self.undo else 'disabled')
        self.forward.configure(state=editable if self.redo else 'disabled')
        fraction = self.loop.swing
        equivalent = (f'{100*fraction:.2f}%' if ':' in self.swing.get()
                      else f'{fraction/(1-fraction):.3g}:1')
        self.percent.configure(text=equivalent if self.clock_valid else '—')
        self.play.configure(text='■  Stop preview' if self.preview else '▶  Preview',
                            bg=GOLD if self.preview else MINT,
                            state='disabled' if self.running or not self.loop.hits or not self.clock_valid else 'normal')
        self.mode.configure(text=('Robot  ·  Locked' if self.running else
                                  'Preview  ·  Locked' if self.preview else ''))
        self.counts.configure(text=f'Snare  {len(self.loop.beats(SNARE))}     Bass  {len(self.loop.beats(BASS))}')
        hint = ('Emergency Hold or Return to edit' if self.running else
                'Bass + snare only   ·   Stop preview to edit' if self.preview else
                'Click to add   ·   Drag to move   ·   Right-click to erase   ·   Swing: 50–75% or ratio')
        problem = self.issue or self.audio_error
        self.status.configure(text=problem or hint, fg=RED if problem else MUTED)

    def _edit(self, hits):
        if self.locked or hits == self.loop.hits:
            return
        self.undo.append(self.loop.hits)
        del self.undo[:-100]
        self.redo.clear()
        self.loop = replace(self.loop, hits=hits)
        self._refresh()

    def _history(self, redo):
        source, dest = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if not self.locked and source:
            self._cancel_drag()
            dest.append(self.loop.hits)
            self.loop = replace(self.loop, hits=source.pop())
            self._refresh()

    def _zoom(self, factor):
        self.zoom = min(8., max(1., self.zoom * factor))
        self._draw()

    def _draw(self):
        c = self.canvas
        if not c.winfo_ismapped():
            return
        self.height = c.winfo_height()
        self.width = max(1, c.winfo_width() - 1) * self.zoom
        c.delete('all')
        self.keys.delete('all')
        c.configure(scrollregion=(0, 0, self.width+1, self.height))
        self.keys.create_text(16, RULER/2, text='BAR', fill=MUTED, anchor='w', font=('Sans', 9, 'bold'))
        for i, (key, label, color) in enumerate((('D#4', 'Snare', MINT), ('C#4', 'Bass', GOLD))):
            y = RULER + i*self.row
            self.keys.create_rectangle(0, y, KEYS, y+self.row, fill='#172025', outline=LINE)
            self.keys.create_rectangle(0, y+1, 4, y+self.row-1, fill=color, outline='')
            self.keys.create_text(16, y+self.row/2, anchor='w', text=key, fill=color, font=('Sans', 11, 'bold'))
            self.keys.create_text(64, y+self.row/2, anchor='w', text=label, fill=TEXT, font=('Sans', 10))
        for bar in range(BARS):
            x = self.x(4 * bar)
            c.create_rectangle(x, 0, self.x(4*bar+4), RULER, fill='#29363b', outline='')
            c.create_rectangle(x, RULER, self.x(4*bar+4), self.height,
                               fill='#222e33' if bar % 2 == 0 else '#1e282d', outline='')
            c.create_text(x+8, RULER/2, anchor='w', text=str(bar+1), fill=TEXT, font=('Sans', 11, 'bold'))
        step = SNAPS[self.snap.get()]
        triplet = self.snap.get().endswith(' T')
        self.points = []
        for tick in range(0, PPQ * BEATS, step):
            x = self.x(beat_at(tick, self.loop.swing, triplet))
            self.points.append((x, tick))
            if tick % PPQ:
                c.create_line(x, RULER, x, self.height, fill=LINE)
        for beat in range(BEATS):
            x = self.x(beat)
            c.create_line(x, 0 if beat%4 == 0 else RULER-6, x, self.height,
                          fill='#708488' if beat%4 == 0 else '#48595e')
            if beat%4 and self.width/BEATS >= 32:
                c.create_text(x+5, RULER/2, anchor='w', text=str(beat%4+1), fill=MUTED, font=('Sans', 9))
        c.create_line(0, RULER+self.row, self.width, RULER+self.row, fill='#47575c')
        smallest = min((b[0]-a[0] for a, b in zip(self.points, self.points[1:])), default=13)
        self.marker_width = max(3, min(13, smallest - 1))
        self.markers = {}
        for hit in self.loop.hits:
            x = self.x(hit.beat(self.loop.swing))
            y = RULER + LANES.index(hit.pitch)*self.row
            color = RED if hit in self.bad else MINT if hit.pitch == SNARE else GOLD
            self.markers[hit] = x
            self._marker(x, y, color)
        c.create_line(0, 0, 0, self.height, fill='#f9fcfa', width=2, tags='cursor', state='hidden')

    def _marker(self, x, y, color, tag='hit'):
        # A fixed-width trigger, not a note with a draggable duration.
        w = self.marker_width
        inset = self.row * .18
        self.canvas.create_rectangle(x+1, y+inset, x+w, y+self.row-inset,
                                     fill=color, outline='', tags=tag)

    @property
    def row(self):
        return (self.height-RULER)/2

    def x(self, beat):
        return beat*self.width/BEATS

    def _target(self, event, existing=True):
        x = self.canvas.canvasx(event.x)
        if self.locked or not self.points or not (0 <= x < self.width and RULER <= event.y < self.height):
            return None
        pitch = LANES[int((event.y-RULER)//self.row)]
        if existing:
            candidates = [(abs(x-xx), h) for h, xx in self.markers.items()
                          if h.pitch == pitch and -1 <= x-xx <= self.marker_width]
            if candidates:
                return min(candidates, key=lambda pair: pair[0])[1]
        _, tick = min(self.points, key=lambda p: abs(p[0]-x))
        return Hit(pitch, tick, self.snap.get().endswith(' T'))

    def _hover(self, event):
        if self.locked or self.drag:
            return
        self.canvas.delete('hover')
        hit = self._target(event)
        if hit and hit not in self.loop.hits:
            self._marker(self.x(hit.beat(self.loop.swing)), RULER + LANES.index(hit.pitch)*self.row,
                         '#60767a', 'hover')

    def _press(self, event):
        self.canvas.focus_set()
        self._cancel_drag()
        hit = self._target(event)
        if hit in self.loop.hits:
            self.drag = hit, event.x, event.y
        elif hit:
            self._edit(self.loop.hits | {hit})

    def _move(self, event):
        if not self.drag or self.locked:
            return
        self.canvas.delete('ghost')
        self.ghost = self._target(event, existing=False)
        if self.ghost:
            self._marker(self.x(self.ghost.beat(self.loop.swing)),
                         RULER + LANES.index(self.ghost.pitch)*self.row, TEXT, 'ghost')

    def _release(self, event):
        if self.drag and not self.locked:
            old, x, y = self.drag
            target = self._target(event, existing=False)
            if target and math.hypot(event.x-x, event.y-y) >= 3:
                self._edit(self.loop.hits - {old} | {target})
        self._cancel_drag()

    def _cancel_drag(self):
        self.drag = self.ghost = None
        self.canvas.delete('ghost')
        self.canvas.delete('hover')

    def _erase(self, event):
        hit = self._target(event)
        if hit in self.loop.hits:
            self._edit(self.loop.hits - {hit})

    def toggle_preview(self):
        if self.preview:
            self.stop_preview()
            return
        if self.running or not self.loop.hits or not self.clock_valid:
            return
        # A physically too-dense pattern can be auditioned, but cannot arm.
        try:
            self._cancel_drag()
            self.preview = self.player(self.loop)
            self.audio_error = ''
        except (ValueError, OSError) as exc:
            self.audio_error = str(exc)
        self._controls()
        self.changed()
        if self.preview:
            self._preview_tick()

    def _preview_tick(self):
        if not self.preview:
            return
        if self.preview.error:
            self.audio_error = self.preview.error
            self.stop_preview()
            return
        self.cursor(self.preview.epoch)
        self.timer = self.window.after(25, self._preview_tick)

    def stop_preview(self):
        if self.preview:
            if self.timer:
                self.window.after_cancel(self.timer)
                self.timer = None
            self.preview.stop()
            self.preview = None
            self.cursor(None)
            self._controls()
            self.changed()

    def set_running(self, running):
        if self.running == running:
            return
        self._cancel_drag()
        self.running = running
        self.cursor(None)
        self._controls()

    def cursor(self, epoch):
        c = self.canvas
        if epoch is None:
            self.position.configure(text='01 : 1')
            c.itemconfigure('cursor', state='hidden')
            return
        if not self.window.winfo_ismapped():
            return
        beat = max(0., time.monotonic() - epoch) / self.loop.period % BEATS
        self.position.configure(text=f'{int(beat//4)+1:02d} : {int(beat%4)+1}')
        x = self.x(beat)
        if not c.canvasx(0) <= x < c.canvasx(c.winfo_width()):
            c.xview_moveto(x / self.width)
        c.coords('cursor', x+1, 0, x+1, self.height)
        c.itemconfigure('cursor', state='normal')


if __name__ == '__main__':
    # Standalone audio-only editor for testing without invoking the robot app.
    root = tk.Tk()
    root.withdraw()
    roll = DrumRoll(root)
    roll.window.protocol('WM_DELETE_WINDOW', root.quit)
    roll.show()
    try:
        root.mainloop()
    finally:
        roll.stop_preview()
        root.destroy()
