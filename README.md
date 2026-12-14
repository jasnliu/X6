# X6 drum loop

- **Editor only:** `./start_beat.sh --piano-roll` opens the native window and
  speaker preview without ROS, camera, microphone, serial or robot setup.
- **In the robot program:** open **PIANO ROLL…** on the usual
  `./start_beat.sh --hardware` panel. Hardware startup still performs its
  normal capture and hi-hat calibration. Use the editor in **that instance**
  to program the robot. Closing the roll window keeps the draft; quitting
  the program discards it. Nothing transfers between instances.

The loop is eight bars of 4/4. Click to add a hit, drag it to move it,
right-click or right-drag to erase. Undo/Redo and Ctrl+Z/Ctrl+Y work on hits.
Use the horizontal scrollbar or mouse wheel to pan and Ctrl+wheel to zoom.
D#4 is snare (MIDI 51), C#4 is bass (49). An empty lane stays silent.
**Preview** or Space plays just these two MuldjordKit samples through
`paplay`. Stop preview before editing or starting the robot.

The default is 100 BPM, 2:1 swing and 1/16 snap. Enter a swing ratio such
as `3:2` or an offbeat percentage such as `60%` (50–75%). As in FL2, ordinary
grids divide the swung halves of each beat, while **T** grids are even
triplets. Snap cannot be bypassed. Changing the snap setting does not move
existing hits. Tempo and swing apply to the whole kit. The ride keeps its
pickup and offbeats after 2 and 4; the hi-hat still closes on 2 and 4.

Red hits are too close for the same drum, including across bar 8 → 1.
You can hear them in preview, but robot **Start** is blocked. Simultaneous
snare and bass are allowed. Current software limits:

- Snare: at least 438 ms, or the preflighted motion + settle + 30 ms if longer.
- Bass: at least 500 ms, retaining the previous 120 BPM quarter-note ceiling.
- Tempo: 20–120 BPM. The shortest ride interval must remain at least 1/6 s.

These are conservative scheduling limits, not measured maximum physical
speeds. Strike settings, individual acoustic lead calibration for the used
drums, feedback checks and stop/return procedures are unchanged.

**Start** freezes the loop before approach and calibration. Each new playback
starts at bar 1. **Emergency Hold** and **Return** cancel the beat and
unlock editing; neither resumes automatically. Hold is not a transport pause:
the existing checked return and fresh capture requirements still apply.

Sample attribution: [MuldjordKit credits](runtime/X5/camera_playback/muldjordkit/CREDITS.txt).
