#!/bin/zsh
# Builds "HealthSync Scribe.app" for this Mac and puts it in /Applications (or the folder given).
#   cd scribe/mac && ./build.sh            ->  /Applications/HealthSync Scribe.app
# Needs the Xcode command line tools (xcode-select --install). The app opens the scribe in this
# folder's parent, so build it from the checkout you run the scribe from.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"; PROJECT="$(cd .. && pwd)"; DEST="${1:-/Applications}"
APP="$HERE/build/HealthSync Scribe.app"; NAME="HealthSync Scribe"
rm -rf build && mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" build/icon.iconset

echo "icon"
swift make_icon.swift build/icon_1024.png
for s in 16 32 128 256 512; do
  sips -z $s $s build/icon_1024.png --out build/icon.iconset/icon_${s}x${s}.png >/dev/null
  sips -z $((s*2)) $((s*2)) build/icon_1024.png --out build/icon.iconset/icon_${s}x${s}@2x.png >/dev/null
done
iconutil -c icns build/icon.iconset -o "$APP/Contents/Resources/AppIcon.icns"

echo "compile"
swiftc -O -target "$(uname -m)-apple-macos13.0" -framework AppKit -framework WebKit \
  HealthSyncScribe.swift -o "$APP/Contents/MacOS/$NAME"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleExecutable</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>ai.healthsync.scribe</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.medical</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>HealthSync AI, FAST NUCES Karachi. Research prototype, not a medical device.</string>
  <key>NSCameraUsageDescription</key><string>Staff take a heart-rate reading from the patient's face with the camera, and photos of paper ECGs.</string>
  <key>NSMicrophoneUsageDescription</key><string>The scribe records the consultation (with the patient's consent) to write the note.</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>ScribeProjectDir</key><string>$PROJECT</string>
</dict></plist>
PLIST

echo "sign (ad hoc, for this Mac)"
codesign --force --deep --sign - "$APP"

echo "install to $DEST"
rm -rf "$DEST/$NAME.app" && cp -R "$APP" "$DEST/"
touch "$DEST/$NAME.app"
echo "done: $DEST/$NAME.app"
