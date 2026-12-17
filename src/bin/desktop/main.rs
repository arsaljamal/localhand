//! localhand desktop: a small floating pill, like Siri. It rests as a dot
//! above the Dock; press Option+Space (or click it) and speak. It listens,
//! works, asks before any change, answers, and goes back to a dot. Everything
//! runs on this computer: the model (Ollama), speech to text (Whisper), the
//! voice (say).
//!
//! The window never resizes: it is a fixed, invisible area, and clicks pass
//! through it except where the pill is drawn.

mod view;

use eframe::egui::{self, Pos2, Rect, Vec2};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use localhand::agent::{self, Limits, Stop};
use localhand::log::Log;
use localhand::model::Ollama;
use localhand::tools::{Approver, Tools};
use localhand::voice::{self, Recorder, Transcriber};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use view::{Action, Phase, Step, View, WINDOW};

/// How long an answer stays before the pill goes back to a dot.
const ANSWER_FOR: Duration = Duration::from_secs(25);
/// How long the greeting shows after launch.
const HELLO_FOR: Duration = Duration::from_secs(6);
/// Space kept free below the window for the Dock.
const ABOVE_DOCK: f32 = 72.0;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("localhand")
            .with_inner_size(WINDOW)
            .with_decorations(false)
            .with_transparent(true)
            .with_has_shadow(false)
            .with_resizable(false)
            .with_always_on_top()
            .with_taskbar(false)
            .with_mouse_passthrough(true),
        ..Default::default()
    };
    eframe::run_native(
        "localhand",
        options,
        Box::new(|cc| {
            view::style(&cc.egui_ctx);
            Ok(Box::new(App::new(cc.egui_ctx.clone())))
        }),
    )
}

/// Appends a line to ~/.localhand/desktop.log (the app has no terminal).
fn trace(line: &str) {
    use std::io::Write;
    let Some(home) = std::env::var_os("HOME") else {
        return;
    };
    let dir = PathBuf::from(home).join(".localhand");
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("desktop.log"))
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = writeln!(f, "{secs} {line}");
    }
}

/// The mouse position and the screen under it, in global points.
#[cfg(target_os = "macos")]
fn mouse_and_screen() -> Option<(Pos2, Rect)> {
    use core_graphics::display::CGDisplay;
    use core_graphics::event::CGEvent;
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
    let source = CGEventSource::new(CGEventSourceStateID::CombinedSessionState).ok()?;
    let p = CGEvent::new(source).ok()?.location();
    let mouse = Pos2::new(p.x as f32, p.y as f32);
    let screen = CGDisplay::active_displays()
        .ok()?
        .into_iter()
        .find_map(|id| {
            let b = CGDisplay::new(id).bounds();
            let r = Rect::from_min_size(
                Pos2::new(b.origin.x as f32, b.origin.y as f32),
                Vec2::new(b.size.width as f32, b.size.height as f32),
            );
            r.contains(mouse).then_some(r)
        })?;
    Some((mouse, screen))
}

#[cfg(not(target_os = "macos"))]
fn mouse_and_screen() -> Option<(Pos2, Rect)> {
    None
}

/// The app in front and its window title (the title needs Screen Recording
/// permission; without it only the app name is seen).
#[cfg(target_os = "macos")]
fn frontmost() -> Option<(String, String)> {
    use core_foundation::array::CFArray;
    use core_foundation::base::{CFType, TCFType};
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::number::CFNumber;
    use core_foundation::string::CFString;
    use core_graphics::window::{
        CGWindowListCopyWindowInfo, kCGNullWindowID, kCGWindowListExcludeDesktopElements,
        kCGWindowListOptionOnScreenOnly,
    };
    let raw = unsafe {
        CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID,
        )
    };
    if raw.is_null() {
        return None;
    }
    let list: CFArray<CFDictionary<CFString, CFType>> =
        unsafe { CFArray::wrap_under_create_rule(raw) };
    for w in list.iter() {
        let get = |k: &str| w.find(CFString::new(k)).map(|v| v.clone());
        let layer = get("kCGWindowLayer")
            .and_then(|v| v.downcast::<CFNumber>())
            .and_then(|n| n.to_i64())
            .unwrap_or(1);
        if layer != 0 {
            continue;
        }
        let owner = get("kCGWindowOwnerName")
            .and_then(|v| v.downcast::<CFString>())
            .map(|s| s.to_string())
            .unwrap_or_default();
        if owner.is_empty() || owner == "localhand" {
            continue;
        }
        let title = get("kCGWindowName")
            .and_then(|v| v.downcast::<CFString>())
            .map(|s| s.to_string())
            .unwrap_or_default();
        return Some((owner, title));
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn frontmost() -> Option<(String, String)> {
    None
}

/// Observes the app in front every 15 seconds while `on` is set, writing to
/// the personal or work store (see localhand::journal).
fn start_journal(on: Arc<std::sync::atomic::AtomicBool>) {
    use localhand::journal::{self, Journal, Rules};
    use std::sync::atomic::Ordering;
    std::thread::spawn(move || {
        let root = journal::default_root();
        let rules_path = root.join("../journal-rules.json");
        if !rules_path.exists() {
            let _ = std::fs::create_dir_all(&root);
            let _ = std::fs::write(
                &rules_path,
                serde_json::to_string_pretty(&Rules::default()).unwrap_or_default(),
            );
        }
        let mut j = Journal::default();
        let mut last_prune = 0;
        let mut logged_first = false;
        loop {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if on.load(Ordering::Relaxed) {
                let rules = Rules::load(&rules_path);
                if let Some((app, title)) = frontmost() {
                    if !logged_first {
                        logged_first = true;
                        let store = rules.classify(&app, &journal::scrub(&title));
                        trace(&format!(
                            "journal first sample: app {app:?}, title seen: {}, store {store:?}",
                            !title.is_empty()
                        ));
                    }
                    if let Some((store, e)) = j.sample(&rules, now, &app, &title) {
                        let _ = journal::write(&root, store, &e);
                    }
                }
            } else if let Some((store, e)) = j.flush() {
                let _ = journal::write(&root, store, &e);
            }
            if now / 86_400 != last_prune {
                last_prune = now / 86_400;
                journal::prune(&root, last_prune as i64);
            }
            std::thread::sleep(Duration::from_secs(15));
        }
    });
}

/// The folder localhand works in: ~/personal if it exists (your projects),
/// otherwise ~/localhand. Started from a terminal, the current folder.
fn default_workspace() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    if cwd != std::path::Path::new("/") {
        return cwd;
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    let personal = home.join("personal");
    if personal.is_dir() {
        return personal;
    }
    let own = home.join("localhand");
    let _ = std::fs::create_dir_all(&own);
    own
}

/// Messages from worker threads to the window.
enum Msg {
    Approval(String, Sender<bool>),
    Finished {
        stop: Stop,
        answer: String,
        error: Option<String>,
        log: PathBuf,
    },
    Heard(String),
    VoiceError(String),
    ModelReady(Result<(), String>),
    Hotkey,
}

struct App {
    ctx: egui::Context,
    view: View,
    started: Instant,
    last_log: Option<PathBuf>,
    shown_at: Instant,
    hello_until: Option<Instant>,
    approval: Option<(String, Sender<bool>)>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    events: Option<Receiver<Value>>,
    recorder: Option<Recorder>,
    teach_by_voice: bool,
    transcriber: Arc<Mutex<Option<Transcriber>>>,
    voice_ready: bool,
    speaking: Option<Child>,
    _hotkeys: Option<GlobalHotKeyManager>,
    /// Where the window sits; None until first placed.
    origin: Option<Pos2>,
    dragged: bool,
    passthrough: bool,
    /// Whether the activity journal is observing (shown on the dot).
    observing: Arc<std::sync::atomic::AtomicBool>,
}

impl App {
    fn new(ctx: egui::Context) -> App {
        let (tx, rx) = channel();
        let transcriber = Arc::new(Mutex::new(None));
        let (slot, done, c) = (transcriber.clone(), tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = Transcriber::load(&voice::default_model_path())
                .map(|t| *slot.lock().unwrap() = Some(t));
            let _ = done.send(Msg::ModelReady(r.map_err(|e| format!("{e:#}"))));
            c.request_repaint();
        });

        // Option+Space anywhere wakes localhand, through an event handler, so it
        // works even while macOS is not redrawing a background app.
        let hotkey = HotKey::new(Some(Modifiers::ALT), Code::Space);
        let manager = GlobalHotKeyManager::new()
            .ok()
            .filter(|m| m.register(hotkey).is_ok());
        trace(&format!(
            "started; hotkey registered: {}",
            manager.is_some()
        ));
        let (htx, hctx, id) = (tx.clone(), ctx.clone(), hotkey.id());
        GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
            if e.id == id && e.state == HotKeyState::Pressed {
                let _ = htx.send(Msg::Hotkey);
                hctx.request_repaint();
            }
        }));
        // Open and close the microphone once in the background, so the first
        // ⌥Space starts listening at once (macOS audio is slow to start the first time).
        std::thread::spawn(|| {
            if let Ok(r) = Recorder::start() {
                let _ = r.stop();
            }
        });
        // Load the model and read the instructions and memory into it now, so
        // the first question does not wait for a cold start (measured 3.5-5.5 s).
        let warm_model = "qwen3:8b".to_string();
        std::thread::spawn(move || {
            let memory = localhand::memory::Memory {
                dir: localhand::memory::Memory::default_dir(),
                search: Some("http://localhost:11434".into()),
            };
            let system = localhand::agent::system_prompt(Some(&memory));
            let m = Ollama {
                base_url: "http://localhost:11434".into(),
                model: warm_model,
            };
            let msgs = [
                localhand::model::Message::new("system", system),
                localhand::model::Message::new("user", "hello"),
            ];
            match m.warm(&msgs, &localhand::tools::specs()) {
                Ok(()) => trace("model warmed"),
                Err(e) => trace(&format!("warm-up failed: {e:#}")),
            }
        });
        // A heartbeat: timers, animation and click-through keep working in the background.
        let beat = ctx.clone();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(80));
                beat.request_repaint();
            }
        });

        let observing = Arc::new(std::sync::atomic::AtomicBool::new(true));
        start_journal(observing.clone());
        trace("journal observing");

        let view = View {
            phase: Phase::Hello,
            hotkey: manager.is_some(),
            workspace: default_workspace().display().to_string(),
            model: "qwen3:8b".into(),
            observing: true,
            ..View::default()
        };
        App {
            ctx,
            view,
            started: Instant::now(),
            last_log: None,
            shown_at: Instant::now(),
            hello_until: Some(Instant::now() + HELLO_FOR),
            approval: None,
            tx,
            rx,
            events: None,
            recorder: None,
            teach_by_voice: false,
            transcriber,
            voice_ready: false,
            speaking: None,
            _hotkeys: manager,
            origin: None,
            dragged: false,
            passthrough: true,
            observing,
        }
    }

    fn say(&mut self, text: &str) {
        self.quiet();
        if self.view.speak_answers {
            self.speaking = voice::speak(text);
        }
    }

    fn quiet(&mut self) {
        if let Some(mut c) = self.speaking.take() {
            let _ = c.kill();
        }
    }

    /// Moves the window to the bottom of the screen under the mouse.
    fn place_on_mouse_screen(&mut self) {
        if self.dragged {
            return;
        }
        let Some((_, screen)) = mouse_and_screen() else {
            return;
        };
        let pos = Pos2::new(
            screen.center().x - WINDOW.x / 2.0,
            screen.bottom() - WINDOW.y - ABOVE_DOCK,
        );
        if self.origin != Some(pos) {
            self.origin = Some(pos);
            self.ctx
                .send_viewport_cmd(egui::ViewportCommand::OuterPosition(pos));
        }
    }

    /// The hotkey or a click: start listening, or stop and send.
    fn talk(&mut self) {
        self.hello_until = None;
        self.place_on_mouse_screen();
        if self.recorder.is_some() {
            self.stop_listening();
        } else if matches!(
            self.view.phase,
            Phase::Idle | Phase::Hello | Phase::Answer | Phase::Asking | Phase::Teaching
        ) {
            self.start_listening();
        }
    }

    fn start_listening(&mut self) {
        if !self.voice_ready {
            trace("talk pressed but the speech model is not ready");
            self.view.status = "the speech model is still loading…".into();
            return;
        }
        self.quiet();
        self.teach_by_voice = self.view.phase == Phase::Teaching;
        match Recorder::start() {
            Ok(r) => {
                trace("listening");
                self.recorder = Some(r);
                self.view.mic_on = true;
                if !matches!(self.view.phase, Phase::Asking | Phase::Teaching) {
                    self.view.phase = Phase::Listening;
                }
            }
            Err(e) => {
                trace(&format!("microphone failed: {e:#}"));
                self.view.status = format!(
                    "Microphone: {e:#}. Allow localhand in System Settings → Privacy & Security → Microphone."
                );
                self.view.phase = Phase::Answer;
                self.view.answer = self.view.status.clone();
                self.view.can_rate = false;
                self.shown_at = Instant::now();
            }
        }
    }

    fn stop_listening(&mut self) {
        let Some(rec) = self.recorder.take() else {
            return;
        };
        self.view.mic_on = false;
        let audio = rec.stop();
        if self.view.phase == Phase::Listening {
            self.view.phase = Phase::Transcribing;
        }
        let (slot, tx, ctx) = (self.transcriber.clone(), self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let msg = match slot.lock().unwrap().as_ref() {
                Some(t) => match t.transcribe(&audio) {
                    Ok(text) => Msg::Heard(text),
                    Err(e) => Msg::VoiceError(format!("{e:#}")),
                },
                None => Msg::VoiceError("the speech model is not loaded".into()),
            };
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    fn run(&mut self, task: String) {
        trace(&format!("task: {task}"));
        self.quiet();
        let v = &mut self.view;
        v.task = task.clone();
        v.steps.clear();
        v.answer.clear();
        v.rated = None;
        v.can_rate = true;
        v.details = false;
        v.phase = Phase::Working;
        v.status = "Thinking…".into();

        let (ev_tx, ev_rx) = channel();
        self.events = Some(ev_rx);
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        let (root, model) = (PathBuf::from(&v.workspace), v.model.clone());
        std::thread::spawn(move || {
            let finish = |stop, answer: String, error: Option<String>, log: PathBuf| {
                let _ = tx.send(Msg::Finished {
                    stop,
                    answer,
                    error,
                    log,
                });
                ctx.request_repaint();
            };
            let mut log = match Log::create(&root) {
                Ok(l) => l.with_sink(ev_tx),
                Err(e) => {
                    return finish(
                        Stop::ModelError,
                        String::new(),
                        Some(format!("cannot write the run log: {e}")),
                        PathBuf::new(),
                    );
                }
            };
            let mut approver = WindowApprover {
                tx: tx.clone(),
                ctx: ctx.clone(),
            };
            let mut tools = Tools {
                root,
                approver: &mut approver,
                memory: Some(localhand::memory::Memory {
                    dir: localhand::memory::Memory::default_dir(),
                    search: Some("http://localhost:11434".into()),
                }),
            };
            let mut m = Ollama {
                base_url: "http://localhost:11434".into(),
                model,
            };
            let r = agent::run(&mut m, &mut tools, &task, &Limits::default(), &mut log);
            finish(r.stop, r.answer, r.error, log.path().to_path_buf());
        });
    }

    fn answer_approval(&mut self, yes: bool) {
        if let Some((_, reply)) = self.approval.take() {
            let _ = reply.send(yes);
            self.view.phase = Phase::Working;
            self.view.status = if yes {
                "Allowed. Working…".into()
            } else {
                "Refused. Working…".into()
            };
        }
    }

    /// Thumbs up or down, or a correction, saved with the run for training.
    fn feedback(&mut self, rating: &'static str, correction: Option<String>) {
        let Some(path) = &self.last_log else { return };
        let mut data = json!({ "rating": rating });
        if let Some(c) = correction {
            data["correction"] = json!(c);
        }
        match Log::append(path, "feedback", data) {
            Ok(()) => {
                self.view.rated = Some(rating);
                self.view.status = "Saved. It will learn from this.".into();
            }
            Err(e) => self.view.status = format!("Could not save: {e}"),
        }
    }

    fn drain(&mut self) {
        while let Some(Ok(ev)) = self.events.as_ref().map(|r| r.try_recv()) {
            if ev.get("kind").and_then(|k| k.as_str()) != Some("tool") {
                continue;
            }
            let args = ev.get("args").cloned().unwrap_or(Value::Null);
            let arg = |k: &str| {
                args.get(k)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let title = match ev.get("name").and_then(|v| v.as_str()).unwrap_or("") {
                "list_dir" => format!("Looking in {}", arg("path")),
                "read_file" => format!("Reading {}", arg("path")),
                "write_file" => format!("Writing {}", arg("path")),
                "run_command" => format!("Running {}", arg("command")),
                other => format!("Using {other}"),
            };
            self.view.status = title.clone();
            self.view.steps.push(Step {
                title,
                detail: ev
                    .get("result")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                refused: ev.get("denied").and_then(|v| v.as_bool()).unwrap_or(false),
            });
        }
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Hotkey => {
                    trace("hotkey pressed");
                    self.talk();
                }
                Msg::Approval(action, reply) => {
                    self.say(&format!("May I {action}?"));
                    self.view.action = action.clone();
                    self.view.status.clear();
                    self.approval = Some((action, reply));
                    self.view.phase = Phase::Asking;
                }
                Msg::Finished {
                    stop,
                    answer,
                    error,
                    log,
                } => {
                    self.approval = None;
                    self.last_log = Some(log).filter(|p| !p.as_os_str().is_empty());
                    let text = match (answer.trim(), error) {
                        (a, _) if !a.is_empty() => a.to_string(),
                        (_, Some(e)) if e.contains("Ollama") => {
                            "I can't reach my model. Is Ollama running? (open the Ollama app, then try again)".to_string()
                        }
                        (_, Some(e)) => format!("I stopped: {e}"),
                        (_, None) => format!("I stopped without an answer ({stop:?})."),
                    };
                    self.say(&text);
                    self.view.answer = text;
                    self.view.can_rate = self.last_log.is_some();
                    self.view.phase = Phase::Answer;
                    self.view.status.clear();
                    self.shown_at = Instant::now();
                }
                Msg::Heard(text) => self.heard(text),
                Msg::VoiceError(e) => {
                    trace(&format!("transcription failed: {e}"));
                    self.view.status = e;
                    if self.view.phase == Phase::Transcribing {
                        self.view.phase = Phase::Idle;
                    }
                }
                Msg::ModelReady(r) => {
                    trace(&format!(
                        "speech model loaded: {:?}",
                        r.as_ref().map(|_| ())
                    ));
                    self.voice_ready = r.is_ok();
                    if let Err(e) = r {
                        self.view.status = format!("voice off: {e}");
                    }
                }
            }
        }
    }

    fn heard(&mut self, raw: String) {
        // Fix names Whisper mishears ("Lachlven" -> "localhand").
        let text = localhand::words::correct(&raw, &[]);
        trace(&format!("heard: {raw:?} -> {text:?}"));
        if text.is_empty() {
            if self.view.phase == Phase::Transcribing {
                self.view.phase = Phase::Idle;
            }
            return;
        }
        if self.view.phase == Phase::Asking {
            let t = text.to_lowercase();
            if ["yes", "allow", "go ahead", "okay", "sure"]
                .iter()
                .any(|w| t.contains(w))
            {
                self.answer_approval(true);
            } else if ["no", "stop", "deny", "don't", "cancel"]
                .iter()
                .any(|w| t.contains(w))
            {
                self.answer_approval(false);
            } else {
                self.view.status = format!("I heard \"{text}\". Say yes or no.");
            }
            return;
        }
        if self.teach_by_voice {
            self.view.teach_text = text;
            self.view.phase = Phase::Teaching;
            return;
        }
        self.run(text);
    }

    fn act(&mut self, a: Action) {
        match a {
            Action::Talk => self.talk(),
            Action::Allow => self.answer_approval(true),
            Action::Deny => self.answer_approval(false),
            Action::Up => self.feedback("up", None),
            Action::Down => self.feedback("down", None),
            Action::Teach => {
                self.view.teach_text = self.view.answer.clone();
                self.view.phase = Phase::Teaching;
            }
            Action::SaveTeach => {
                let c = self.view.teach_text.trim().to_string();
                if !c.is_empty() {
                    self.feedback("down", Some(c));
                    self.view.phase = Phase::Answer;
                    self.shown_at = Instant::now();
                }
            }
            Action::Details => self.view.details = !self.view.details,
            Action::Close => {
                self.quiet();
                self.view.phase = Phase::Idle;
            }
            Action::Quiet => self.quiet(),
            Action::Quit => self.ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Action::ForgetToday => {
                let day = localhand::recall::date(localhand::recall::today());
                localhand::journal::forget_day(&localhand::journal::default_root(), &day);
                trace("journal: forgot today");
            }
            Action::DragStart => {
                self.dragged = true;
                self.ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
            }
        }
    }

    /// Lets clicks through the window except over the pill (or an open menu).
    fn update_passthrough(&mut self, content: Rect) {
        let Some((mouse, _)) = mouse_and_screen() else {
            return;
        };
        let origin = self
            .ctx
            .input(|i| i.viewport().outer_rect.map(|r| r.min))
            .or(self.origin);
        let Some(origin) = origin else { return };
        let local = mouse - origin.to_vec2();
        let busy =
            egui::Popup::is_any_open(&self.ctx) || self.ctx.memory(|m| m.focused().is_some());
        let over = content.expand(8.0).contains(local) || busy;
        if over == self.passthrough {
            self.passthrough = !over;
            self.ctx
                .send_viewport_cmd(egui::ViewportCommand::MousePassthrough(!over));
        }
    }
}

/// Asks the person through the pill, and waits for the click or the spoken answer.
struct WindowApprover {
    tx: Sender<Msg>,
    ctx: egui::Context,
}

impl Approver for WindowApprover {
    fn approve(&mut self, action: &str) -> bool {
        let (reply, answer) = channel();
        if self
            .tx
            .send(Msg::Approval(action.to_string(), reply))
            .is_err()
        {
            return false;
        }
        self.ctx.request_repaint();
        answer.recv().unwrap_or(false)
    }
}

impl eframe::App for App {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0] // the window is invisible; only the pill is drawn
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.origin.is_none() {
            self.place_on_mouse_screen();
        }
        self.drain();
        if self.hello_until.is_some_and(|t| Instant::now() > t) {
            self.hello_until = None;
            if self.view.phase == Phase::Hello {
                self.view.phase = Phase::Idle;
            }
        }
        if self.view.phase == Phase::Answer
            && !self.view.details
            && self.shown_at.elapsed() > ANSWER_FOR
            && self.passthrough
        {
            self.view.phase = Phase::Idle;
        }
        self.view.time = self.started.elapsed().as_secs_f32();
        self.view.levels = self
            .recorder
            .as_ref()
            .map(|r| r.levels(28))
            .unwrap_or_default();
        self.view.speaking = self
            .speaking
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)));

        let (actions, content) = view::draw(ui.ctx(), &mut self.view);
        self.observing
            .store(self.view.observing, std::sync::atomic::Ordering::Relaxed);
        for a in actions {
            self.act(a);
        }
        self.update_passthrough(content);
    }
}
