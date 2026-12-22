import AppKit
import Foundation
import WebKit

// Tier-2 macOS PDF helper (used when no Chrome/Edge/Chromium browser is available).
// Usage: marklens-pdf <input.html> <output.pdf>
guard CommandLine.arguments.count == 3 else {
    fputs("Usage: marklens-pdf <input.html> <output.pdf>\n", stderr)
    exit(1)
}

let inputURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])

class PDFExporter: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let outputURL: URL
    var done = false
    var exitCode: Int32 = 1

    init(inputURL: URL, outputURL: URL) {
        self.outputURL = outputURL
        let cfg = WKWebViewConfiguration()
        // A4 width at 72 DPI ≈ 595 pt (with margins ~ 505 pt content)
        self.webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 595, height: 842), configuration: cfg)
        super.init()
        self.webView.navigationDelegate = self
        let readAccess = inputURL.deletingLastPathComponent()
        self.webView.loadFileURL(inputURL, allowingReadAccessTo: readAccess)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
            let pi = NSPrintInfo()
            pi.paperSize = NSSize(width: 595.28, height: 841.89) // A4 in pt
            pi.topMargin = 36
            pi.bottomMargin = 36
            pi.leftMargin = 36
            pi.rightMargin = 36
            pi.horizontalPagination = .fit
            pi.verticalPagination = .automatic
            pi.isVerticallyCentered = false
            pi.jobDisposition = .save
            pi.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = self.outputURL

            let op = webView.printOperation(with: pi)
            op.showsPrintPanel = false
            op.showsProgressPanel = false
            let ok = op.run()
            self.exitCode = ok ? 0 : 1
            self.done = true
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fputs("Navigation failed: \(error.localizedDescription)\n", stderr)
        self.exitCode = 1
        self.done = true
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let exporter = PDFExporter(inputURL: inputURL, outputURL: outputURL)
let deadline = Date().addingTimeInterval(20)
while !exporter.done && Date() < deadline {
    RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
}
exit(exporter.done ? exporter.exitCode : 2)
