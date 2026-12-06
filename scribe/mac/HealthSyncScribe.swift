// HealthSync Scribe for macOS: a window around the scribe running on this Mac.
//
// On launch it starts what the scribe needs (Docker Desktop, the local AI through Ollama, the
// scribe containers), shows progress while they start, then opens the scribe at localhost:8090.
// Quitting leaves the scribe running so the next launch is instant; "Stop the scribe and quit"
// in the app menu shuts it down. Build with ./build.sh (no Xcode project needed).
import AppKit
import WebKit

let scribeURL = URL(string: "http://localhost:8090/")!
let projectDir = (Bundle.main.object(forInfoDictionaryKey: "ScribeProjectDir") as? String) ?? ""
let searchPath = ["/opt/homebrew/bin", "/usr/local/bin", "/Applications/Docker.app/Contents/Resources/bin",
                  "/usr/bin", "/bin", "/usr/sbin", "/sbin"].joined(separator: ":")

// ---------------- small helpers ----------------
@discardableResult
func run(_ command: String, wait: Bool = true) -> (code: Int32, out: String) {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/bin/zsh")
    p.arguments = ["-c", command]
    var env = ProcessInfo.processInfo.environment
    env["PATH"] = searchPath
    p.environment = env
    if !projectDir.isEmpty { p.currentDirectoryURL = URL(fileURLWithPath: projectDir) }
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = pipe
    do { try p.run() } catch { return (127, "\(error)") }
    if !wait { return (0, "") }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    return (p.terminationStatus, String(data: data, encoding: .utf8) ?? "")
}

func reachable(_ url: String, timeout: TimeInterval = 2) -> Bool {
    var ok = false
    let sem = DispatchSemaphore(value: 0)
    var req = URLRequest(url: URL(string: url)!)
    req.timeoutInterval = timeout
    URLSession.shared.dataTask(with: req) { _, resp, _ in
        ok = ((resp as? HTTPURLResponse)?.statusCode ?? 0) < 500 && resp != nil
        sem.signal()
    }.resume()
    _ = sem.wait(timeout: .now() + timeout + 1)
    return ok
}

func waitFor(seconds: Int, _ check: () -> Bool) -> Bool {
    for _ in 0..<seconds {
        if check() { return true }
        Thread.sleep(forTimeInterval: 1)
    }
    return check()
}

// ---------------- the start-up screen ----------------
let startPage = """
<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;height:100vh;display:grid;place-items:center;background:#f3f5f6;color:#17212b;
font:15px/1.5 -apple-system,system-ui,sans-serif;-webkit-user-select:none;cursor:default}
.box{text-align:center;max-width:440px;padding:24px}
h1{font-size:22px;font-weight:600;margin:18px 0 4px;letter-spacing:-.01em}
p{color:#5e6b77;margin:0}
ol{list-style:none;padding:0;margin:26px auto 0;text-align:left;display:inline-block}
li{display:flex;gap:10px;align-items:center;padding:5px 0;color:#8a96a1}
li i{width:18px;height:18px;border-radius:50%;border:2px solid #dde3e7;flex:none;box-sizing:border-box}
li.on{color:#17212b}li.on i{border-color:#2b44a8;border-top-color:transparent;animation:s .9s linear infinite}
li.done{color:#5e6b77}li.done i{background:#1e7a4c;border-color:#1e7a4c}
li.bad{color:#c8312b}li.bad i{background:#c8312b;border-color:#c8312b}
@keyframes s{to{transform:rotate(360deg)}}
#err{color:#c8312b;margin-top:16px;white-space:pre-wrap;font-size:13px;text-align:left}
button{margin-top:18px;font:inherit;font-weight:500;padding:9px 18px;border-radius:6px;border:0;background:#2b44a8;color:#fff;cursor:pointer}
</style></head><body><div class="box">
<svg width="56" height="56" viewBox="0 0 30 30"><rect width="30" height="30" rx="8" fill="#2b44a8"/><path d="M7 15h4l2-6 4 12 2-6h4" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
<h1>Starting HealthSync Scribe</h1><p>This takes a few seconds, or about a minute after a restart.</p>
<ol><li id="docker"><i></i>Docker</li><li id="ai"><i></i>Local AI for notes</li><li id="scribe"><i></i>Scribe and hospital system</li><li id="speech"><i></i>Speech model</li></ol>
<div id="err"></div><div id="retry" style="display:none"><button onclick="window.webkit.messageHandlers.app.postMessage('retry')">Try again</button></div>
</div><script>
function step(id, state){ document.getElementById(id).className = state; }
function fail(msg){ document.getElementById('err').textContent = msg; document.getElementById('retry').style.display = 'block'; }
</script></body></html>
"""

// ---------------- app ----------------
final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate,
                         WKScriptMessageHandler, WKDownloadDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var popups: [NSWindow] = []

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()
        let ucc = WKUserContentController()
        ucc.add(self, name: "app")
        // window.print() in a web view does nothing by default: hand it to the Mac print dialog
        ucc.addUserScript(WKUserScript(source: "window.print = () => window.webkit.messageHandlers.app.postMessage('print');",
                                       injectionTime: .atDocumentStart, forMainFrameOnly: false))
        config.userContentController = ucc
        web = WKWebView(frame: .zero, configuration: config)
        web.uiDelegate = self
        web.navigationDelegate = self
        web.allowsMagnification = true
        if #available(macOS 13.3, *) { web.isInspectable = true }

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1360, height: 860),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "HealthSync Scribe"
        window.minSize = NSSize(width: 760, height: 560)
        window.contentView = web
        window.setFrameAutosaveName("MainWindow")
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        start()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    // ---- start everything, reporting progress on the start-up screen ----
    func start() {
        web.loadHTMLString(startPage, baseURL: nil)
        DispatchQueue.global(qos: .userInitiated).async { self.bringUp() }
    }

    func js(_ code: String) { DispatchQueue.main.async { self.web.evaluateJavaScript(code) } }
    func step(_ id: String, _ state: String) { js("step('\(id)','\(state)')") }
    func fail(_ id: String, _ message: String) {
        step(id, "bad")
        let safe = message.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "'", with: "\\'")
            .replacingOccurrences(of: "\n", with: "\\n")
        js("fail('\(safe)')")
    }

    func bringUp() {
        Thread.sleep(forTimeInterval: 0.4)                      // let the start-up page render
        if reachable(scribeURL.absoluteString + "healthz") {       // already running: open straight away
            ["docker", "ai", "scribe", "speech"].forEach { step($0, "done") }
            return openScribe()
        }
        // 1. Docker
        step("docker", "on")
        if run("docker info").code != 0 {
            run("open -a Docker")
            if !waitFor(seconds: 150, { run("docker info").code == 0 }) {
                return fail("docker", "Docker did not start. Open Docker Desktop, wait until it says it is running, then press Try again.")
            }
        }
        step("docker", "done")
        // 2. Local AI (only needed when the scribe writes notes with the local model)
        step("ai", "on")
        if !reachable("http://localhost:11434/api/tags") {
            if run("command -v ollama").code == 0 {
                run("nohup ollama serve >/tmp/healthsync-ollama.log 2>&1 &", wait: false)
                if !waitFor(seconds: 30, { reachable("http://localhost:11434/api/tags") }) {
                    return fail("ai", "The local AI (Ollama) did not start. See /tmp/healthsync-ollama.log, then press Try again.")
                }
            }
        }
        step("ai", "done")
        // 3. The scribe and the demo hospital system
        step("scribe", "on")
        if projectDir.isEmpty || !FileManager.default.fileExists(atPath: projectDir + "/docker-compose.yml") {
            return fail("scribe", "The scribe folder was not found (\(projectDir)). Rebuild the app with mac/build.sh.")
        }
        let up = run("docker compose up -d")
        if up.code != 0 { return fail("scribe", "docker compose up failed:\n" + String(up.out.suffix(600))) }
        step("scribe", "done")
        // 4. The speech model loads when the scribe starts
        step("speech", "on")
        if !waitFor(seconds: 240, { reachable(scribeURL.absoluteString + "healthz") }) {
            return fail("speech", "The scribe did not answer at localhost:8090. Check: docker compose logs scribe")
        }
        step("speech", "done")
        openScribe()
    }

    func openScribe() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { self.web.load(URLRequest(url: scribeURL)) }
        if let path = ProcessInfo.processInfo.environment["HEALTHSYNC_SNAPSHOT"] {   // for checking the app
            DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self.snapshot(to: path) }
        }
    }

    func snapshot(to path: String) {
        web.evaluateJavaScript("JSON.stringify({mic: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia), rec: typeof MediaRecorder, title: document.title})") { r, _ in
            try? ((r as? String) ?? "").write(toFile: path + ".json", atomically: true, encoding: .utf8)
        }
        web.takeSnapshot(with: nil) { image, _ in
            guard let image, let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
                  let png = rep.representation(using: .png, properties: [:]) else { return }
            try? png.write(to: URL(fileURLWithPath: path))
        }
    }

    // ---- messages from the page ----
    func userContentController(_ ucc: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let text = message.body as? String else { return }
        if text == "retry" { start() }
        if text == "print", let view = message.webView {
            let op = view.printOperation(with: NSPrintInfo.shared)
            op.view?.frame = view.bounds
            op.runModal(for: view.window ?? window, delegate: nil, didRun: nil, contextInfo: nil)
        }
    }

    // ---- microphone and camera: allowed for the scribe on this Mac only ----
    @available(macOS 12.0, *)
    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(origin.host == "localhost" || origin.host == "127.0.0.1" ? .grant : .deny)
    }

    // ---- "Upload a recording instead" ----
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = false
        panel.beginSheetModal(for: webView.window ?? window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }

    // ---- window.open (the printable patient summary) opens a small window ----
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        let view = WKWebView(frame: .zero, configuration: configuration)
        view.uiDelegate = self
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 720, height: 640),
                         styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
        w.title = "Patient summary"
        w.contentView = view
        w.isReleasedWhenClosed = false
        w.center()
        w.makeKeyAndOrderFront(nil)
        popups.append(w)
        return view
    }

    func webViewDidClose(_ webView: WKWebView) {
        for w in popups where w.contentView === webView { w.close() }
        popups.removeAll { $0.contentView === webView }
    }

    // ---- links: the scribe stays in the app, anything else opens in the browser; downloads go to Downloads ----
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload { return decisionHandler(.download) }
        if let url = action.request.url, let host = url.host, host != "localhost", host != "127.0.0.1",
           url.scheme == "http" || url.scheme == "https", action.targetFrame?.isMainFrame ?? true,
           action.navigationType == .linkActivated {
            NSWorkspace.shared.open(url)
            return decisionHandler(.cancel)
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        let dir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask)[0]
        var url = dir.appendingPathComponent(suggestedFilename)
        var n = 1
        while FileManager.default.fileExists(atPath: url.path) {
            url = dir.appendingPathComponent("\(n)-\(suggestedFilename)"); n += 1
        }
        completionHandler(url)
    }

    func downloadDidFinish(_ download: WKDownload) {
        NSWorkspace.shared.activateFileViewerSelecting([FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask)[0]])
    }

    // ---- menus (an Edit menu is what makes copy and paste work in the page) ----
    func buildMenu() {
        let main = NSMenu()
        func add(_ title: String, _ items: [NSMenuItem]) {
            let item = NSMenuItem()
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            item.submenu = menu
            main.addItem(item)
        }
        func mi(_ title: String, _ sel: Selector?, _ key: String, _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: sel, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            return i
        }
        add("HealthSync Scribe", [
            mi("About HealthSync Scribe", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), ""),
            .separator(),
            mi("Hide HealthSync Scribe", #selector(NSApplication.hide(_:)), "h"),
            .separator(),
            mi("Stop the Scribe and Quit", #selector(stopAndQuit), "q", [.command, .option]),
            mi("Quit HealthSync Scribe", #selector(NSApplication.terminate(_:)), "q"),
        ])
        add("Edit", [
            mi("Undo", Selector(("undo:")), "z"), mi("Redo", Selector(("redo:")), "Z"), .separator(),
            mi("Cut", #selector(NSText.cut(_:)), "x"), mi("Copy", #selector(NSText.copy(_:)), "c"),
            mi("Paste", #selector(NSText.paste(_:)), "v"), mi("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        add("View", [
            mi("Reload", #selector(reload), "r"),
            mi("Actual Size", #selector(zoomReset), "0"), mi("Zoom In", #selector(zoomIn), "="),
            mi("Zoom Out", #selector(zoomOut), "-"), .separator(),
            mi("Open in Browser", #selector(openInBrowser), "b", [.command, .shift]),
            mi("Open Hospital System (demo)", #selector(openErp), "e", [.command, .shift]),
        ])
        add("Window", [mi("Minimize", #selector(NSWindow.miniaturize(_:)), "m"),
                       mi("Close", #selector(NSWindow.performClose(_:)), "w")])
        NSApp.mainMenu = main
    }

    @objc func reload() {
        if web.url?.host == nil { start() } else { web.reload() }
    }
    @objc func zoomIn() { web.pageZoom = min(web.pageZoom + 0.1, 2) }
    @objc func zoomOut() { web.pageZoom = max(web.pageZoom - 0.1, 0.6) }
    @objc func zoomReset() { web.pageZoom = 1 }
    @objc func openInBrowser() { NSWorkspace.shared.open(scribeURL) }
    @objc func openErp() { NSWorkspace.shared.open(URL(string: "http://localhost:8091/")!) }
    @objc func stopAndQuit() {
        window.title = "Stopping the scribe…"
        DispatchQueue.global().async {
            run("docker compose stop")
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
