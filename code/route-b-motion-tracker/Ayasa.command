#!/bin/zsh
set -eu
cd "${0:A:h}"
app="$PWD/AI Orchestra Motion Tracker.app/Contents/MacOS/MotionTracker"
clips=("$HOME"/Downloads/*Ayasa*BV1eAtgzuEn9*.mp4(N.))
if (( ${#clips} )); then
    exec "$app" --clip "$clips[1]" 01:38 01:48
fi
exec "$app"
