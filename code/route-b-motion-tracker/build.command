#!/bin/zsh
set -e
cd "${0:A:h}"
name="AI Orchestra Motion Tracker"
dest="$PWD/$name.app/Contents"
mkdir -p "$dest/MacOS" "$dest/Resources"
swiftc -swift-version 5 -parse-as-library -module-cache-path "${TMPDIR:-/tmp}/MotionSwiftCache" src/Tracker.swift -o "$dest/MacOS/MotionTracker"
cp src/tracker.py "$dest/Resources/"
cp src/Info.plist "$dest/"
codesign --force --sign - "$dest:h"
codesign --verify --strict "$dest:h"
