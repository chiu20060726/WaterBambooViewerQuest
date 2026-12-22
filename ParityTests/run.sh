#!/usr/bin/env bash
# Differential test: the ORIGINAL iOS Swift sources vs. this port's C# Core.
# Swift files are extracted verbatim from WaterBambooViewer.zip on every run.
set -euo pipefail
cd "$(dirname "$0")"
B=build
mkdir -p "$B/ios"
ZIP="${IOS_ZIP:-../../WaterBambooViewer.zip}"
for f in BYTETracker DetectionModels LocateDetector MotionDetector; do
  unzip -p "$ZIP" "WaterBambooViewer/WaterBambooViewer/$f.swift" > "$B/ios/$f.swift"
done

# Command Line Tools toolchain directly (xcrun needs the Xcode license accepted).
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
SWIFTC=/Library/Developer/CommandLineTools/usr/bin/swiftc
"$SWIFTC" -O -sdk "$SDK" "$B"/ios/*.swift swift/main.swift -o "$B/swift_harness" 2> "$B/swiftc.log" ||
  { cat "$B/swiftc.log"; exit 1; }

DOTNET=$(command -v dotnet || echo /Applications/Unity/Hub/Editor/6000.5.2f1/Unity.app/Contents/Resources/Scripting/DotNetSdk/dotnet)
"$DOTNET" build csharp -c Release -o "$B/csharp" --nologo -v q -clp:NoSummary

python3 -I gen_scenarios.py "$B"
SWIFT_DETERMINISTIC_HASHING=1 "$B/swift_harness" "$B/scenarios.json" > "$B/swift.json"
"$DOTNET" "$B/csharp/ParityHarness.dll" "$B/scenarios.json" > "$B/csharp.json"
python3 -I compare.py "$B/swift.json" "$B/csharp.json"
