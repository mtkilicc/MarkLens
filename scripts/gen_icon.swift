import AppKit
import CoreGraphics
import Foundation

// Usage: swift gen_icon.swift /path/to/MarkLens.iconset
guard CommandLine.arguments.count == 2 else {
    fputs("Usage: gen_icon.swift <iconset_dir>\n", stderr)
    exit(1)
}
let outDir = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func drawIcon(size: Int) -> Data? {
    let s = CGFloat(size)
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    ) else { return nil }

    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    guard let ctx = NSGraphicsContext.current?.cgContext else { return nil }

    // Background rounded squircle (macOS proportions)
    let inset = s * 0.08
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let radius = rect.width * 0.225
    let path = NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius)

    // Deep slate-indigo gradient
    let grad = NSGradient(colors: [
        NSColor(calibratedRed: 0.07, green: 0.13, blue: 0.24, alpha: 1.0),
        NSColor(calibratedRed: 0.12, green: 0.30, blue: 0.56, alpha: 1.0),
    ])!
    grad.draw(in: path, angle: -55)

    // Subtle border highlight
    NSColor(white: 1.0, alpha: 0.16).setStroke()
    path.lineWidth = max(1.0, s * 0.012)
    path.stroke()

    // Split-pane inner sheet
    let pad = s * 0.20
    let sheet = CGRect(x: pad, y: pad, width: s - pad * 2, height: s - pad * 2)
    let sheetRadius = s * 0.07
    let sheetPath = NSBezierPath(roundedRect: sheet, xRadius: sheetRadius, yRadius: sheetRadius)
    NSColor(white: 1.0, alpha: 0.94).setFill()
    sheetPath.fill()

    // Left pane slight tint (Edit side)
    ctx.saveGState()
    sheetPath.addClip()
    let leftPane = CGRect(x: sheet.minX, y: sheet.minY, width: sheet.width * 0.48, height: sheet.height)
    NSColor(calibratedRed: 0.93, green: 0.95, blue: 0.98, alpha: 1.0).setFill()
    ctx.fill(leftPane)

    // Center split divider
    let divRect = CGRect(x: sheet.minX + sheet.width * 0.48 - s * 0.008, y: sheet.minY, width: max(1.0, s * 0.016), height: sheet.height)
    NSColor(calibratedRed: 0.04, green: 0.41, blue: 0.85, alpha: 0.85).setFill()
    ctx.fill(divRect)
    ctx.restoreGState()

    // Left pane "M" glyph
    let font = NSFont.systemFont(ofSize: s * 0.22, weight: .heavy)
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: NSColor(calibratedRed: 0.07, green: 0.16, blue: 0.30, alpha: 1.0),
    ]
    let mStr = NSAttributedString(string: "M", attributes: attrs)
    let mSize = mStr.size()
    let mOrigin = CGPoint(
        x: leftPane.midX - mSize.width / 2,
        y: leftPane.midY - mSize.height / 2 + s * 0.01
    )
    mStr.draw(at: mOrigin)

    // Right pane preview lines (heading + body + accent block)
    let rx = sheet.minX + sheet.width * 0.55
    let rw = sheet.width * 0.36
    let lineH = max(1.5, s * 0.036)

    func drawBar(yFrac: CGFloat, wFrac: CGFloat, h: CGFloat, color: NSColor) {
        let r = CGRect(x: rx, y: sheet.minY + sheet.height * yFrac, width: rw * wFrac, height: h)
        let bp = NSBezierPath(roundedRect: r, xRadius: h / 2, yRadius: h / 2)
        color.setFill()
        bp.fill()
    }
    let blue = NSColor(calibratedRed: 0.04, green: 0.41, blue: 0.85, alpha: 1.0)
    let slate = NSColor(calibratedRed: 0.45, green: 0.52, blue: 0.62, alpha: 0.78)
    let mint = NSColor(calibratedRed: 0.10, green: 0.62, blue: 0.40, alpha: 0.75)

    drawBar(yFrac: 0.74, wFrac: 0.85, h: lineH * 1.25, color: blue)
    drawBar(yFrac: 0.58, wFrac: 1.00, h: lineH * 0.85, color: slate)
    drawBar(yFrac: 0.45, wFrac: 0.78, h: lineH * 0.85, color: slate)
    drawBar(yFrac: 0.24, wFrac: 0.92, h: lineH * 2.10, color: mint)

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])
}

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (name, px) in specs {
    if let data = drawIcon(size: px) {
        try data.write(to: outDir.appendingPathComponent(name))
    }
}
print("Generated \(specs.count) icon PNGs in \(outDir.path)")
