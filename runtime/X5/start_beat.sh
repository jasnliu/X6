#!/usr/bin/env bash
set -e
cd "$(dirname "$(readlink -f "$0")")"
if [[ $# == 1 && $1 == --piano-roll ]]; then
    # Just the same editor and audio preview. Do not initialize ROS or hardware.
    exec /usr/bin/python3 -m camera_playback.drum_roll
fi
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=92
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec /usr/bin/python3 launch_right_camera_playback.py "$@"
