// Draws the app icon (ink-blue rounded square with a pulse line) at 1024 px: swift make_icon.swift out.png
import AppKit
let size: CGFloat = 1024
let img = NSImage(size: NSSize(width: size, height: size))
img.lockFocus()
let inset: CGFloat = 100                                    // macOS icon grid: art inside an 824 px square
let rect = NSRect(x: inset, y: inset, width: size - 2 * inset, height: size - 2 * inset)
let shadow = NSShadow(); shadow.shadowBlurRadius = 24; shadow.shadowOffset = NSSize(width: 0, height: -10)
shadow.shadowColor = NSColor(white: 0, alpha: 0.28); shadow.set()
let tile = NSBezierPath(roundedRect: rect, xRadius: 185, yRadius: 185)
NSGradient(starting: NSColor(srgbRed: 0.85, green: 0.96, blue: 0.47, alpha: 1),
           ending: NSColor(srgbRed: 0.80, green: 0.93, blue: 0.38, alpha: 1))!.draw(in: tile, angle: -90)
NSShadow().set()
let p = NSBezierPath()                                      // the same pulse as the logo: M7 15h4l2-6 4 12 2-6h4 (30-unit box)
let s = rect.width / 30, ox = rect.minX, oy = rect.minY
func pt(_ x: CGFloat, _ y: CGFloat) -> NSPoint { NSPoint(x: ox + x * s, y: oy + (30 - y) * s) }
p.move(to: pt(7, 15)); p.line(to: pt(11, 15)); p.line(to: pt(13, 9)); p.line(to: pt(17, 21)); p.line(to: pt(19, 15)); p.line(to: pt(23, 15))
p.lineWidth = 2.1 * s; p.lineCapStyle = .round; p.lineJoinStyle = .round
NSColor(srgbRed: 0.07, green: 0.09, blue: 0.15, alpha: 1).setStroke(); p.stroke()
img.unlockFocus()
let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
