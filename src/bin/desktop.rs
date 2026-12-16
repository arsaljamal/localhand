//! localhand desktop: a small floating pill. It waits as a dot at the bottom
//! of the screen; press Option+Space (or click it) and speak. It shows a live
//! waveform while listening, the current step while working, asks before any
//! change, shows the answer, then fades back to a dot. Everything runs on
//! this computer: the model (Ollama), speech to text (Whisper), the voice (say).

use eframe::egui::{self, Color32, CornerRadius, Pos2, RichText, Sense, Stroke, Vec2};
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

const DOT: f32 = 44.0;
const PILL_W: f32 = 440.0;
const PILL_H: f32 = 56.0;
const CARD_W: f32 = 520.0;
/// How long an answer stays before the pill fades back to a dot.
const ANSWER_FOR: Duration = Duration::from_secs(20);
/// How long the "I'm here" greeting shows after launch.
const HELLO_FOR: Duration = Duration::from_secs(8);

/// Appends a line to ~/.localhand/desktop.log, so problems can be traced
/// after the fact (the app has no terminal).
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

/// The screen under the mouse pointer, in global points (top-left origin).
#[cfg(target_os = "macos")]
fn screen_under_mouse() -> Option<egui::Rect> {
    use core_graphics::display::CGDisplay;
    use core_graphics::event::CGEvent;
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
    let source = CGEventSource::new(CGEventSourceStateID::CombinedSessionState).ok()?;
    let p = CGEvent::new(source).ok()?.location();
    CGDisplay::active_displays()
        .ok()?
        .into_iter()
        .find_map(|id| {
            let b = CGDisplay::new(id).bounds();
            let inside = p.x >= b.origin.x
                && p.x < b.origin.x + b.size.width
                && p.y >= b.origin.y
                && p.y < b.origin.y + b.size.height;
            inside.then(|| {
                egui::Rect::from_min_size(
                    Pos2::new(b.origin.x as f32, b.origin.y as f32),
                    Vec2::new(b.size.width as f32, b.size.height as f32),
                )
            })
        })
}

#[cfg(not(target_os = "macos"))]
fn screen_under_mouse() -> Option<egui::Rect> {
    None
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("localhand")
            .with_inner_size([DOT, DOT])
            .with_decorations(false)
            .with_transparent(true)
            .with_has_shadow(false)
            .with_resizable(false)
            .with_always_on_top()
            .with_taskbar(false),
        ..Default::default()
    };
    eframe::run_native(
        "localhand",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc.egui_ctx.clone())))),
    )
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

#[derive(PartialEq)]
enum Phase {
    Idle,
    Listening,
    Transcribing,
    Working,
    Asking,
    Answer,
    Teaching,
}

struct Step {
    title: String,
    detail: String,
    refused: bool,
}

struct App {
    ctx: egui::Context,
    phase: Phase,
    workspace: String,
    model: String,
    task: String,
    status: String,
    answer: String,
    rated: Option<&'static str>,
    teach_text: String,
    steps: Vec<Step>,
    details: bool,
    last_log: Option<PathBuf>,
    shown_at: Instant,
    approval: Option<(String, Sender<bool>)>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    events: Option<Receiver<Value>>,
    recorder: Option<Recorder>,
    teach_by_voice: bool,
    transcriber: Arc<Mutex<Option<Transcriber>>>,
    voice_ready: bool,
    speak_answers: bool,
    speaking: Option<Child>,
    _hotkeys: Option<GlobalHotKeyManager>,
    size: Vec2,
    dragged: bool,
    /// The screen the pill sits on: the one under the mouse at launch and at each ⌥Space.
    screen: Option<egui::Rect>,
    hello_until: Option<Instant>,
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

        // Option+Space anywhere on the Mac wakes localhand.
        let hotkey = HotKey::new(Some(Modifiers::ALT), Code::Space);
        let manager = GlobalHotKeyManager::new()
            .ok()
            .filter(|m| m.register(hotkey).is_ok());
        trace(&format!(
            "started; hotkey registered: {}",
            manager.is_some()
        ));
        // The hotkey wakes the window straight away, even when macOS is not
        // redrawing a background app.
        let (htx, hctx, id) = (tx.clone(), ctx.clone(), hotkey.id());
        GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
            if e.id == id && e.state == HotKeyState::Pressed {
                let _ = htx.send(Msg::Hotkey);
                hctx.request_repaint();
            }
        }));
        // A heartbeat so timers (greeting, fading answers) run in the background too.
        let beat = ctx.clone();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(250));
                beat.request_repaint();
            }
        });

        let cwd = std::env::current_dir().unwrap_or_default();
        let workspace = if cwd == std::path::Path::new("/") {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_default()
                .join("localhand");
            let _ = std::fs::create_dir_all(&home);
            home
        } else {
            cwd
        };
        App {
            ctx,
            phase: Phase::Idle,
            workspace: workspace.display().to_string(),
            model: "qwen3:8b".into(),
            task: String::new(),
            status: if manager.is_some() {
                "⌥Space to talk".into()
            } else {
                "click to talk".into()
            },
            answer: String::new(),
            rated: None,
            teach_text: String::new(),
            steps: Vec::new(),
            details: false,
            last_log: None,
            shown_at: Instant::now(),
            approval: None,
            tx,
            rx,
            events: None,
            recorder: None,
            teach_by_voice: false,
            transcriber,
            voice_ready: false,
            speak_answers: true,
            speaking: None,
            _hotkeys: manager,
            size: Vec2::ZERO, // so the first frame places the dot
            dragged: false,
            screen: screen_under_mouse(),
            hello_until: Some(Instant::now() + HELLO_FOR),
        }
    }

    fn say(&mut self, text: &str) {
        self.quiet();
        if self.speak_answers {
            self.speaking = voice::speak(text);
        }
    }

    fn quiet(&mut self) {
        if let Some(mut c) = self.speaking.take() {
            let _ = c.kill();
        }
    }

    /// The hotkey or a click on the dot: start listening, or stop and send.
    fn talk(&mut self) {
        self.hello_until = None;
        let here = screen_under_mouse();
        if !self.dragged && here.is_some() && here != self.screen {
            self.screen = here;
            self.size = Vec2::ZERO; // move to the screen you are looking at
        }
        if self.recorder.is_some() {
            self.stop_listening();
        } else if matches!(
            self.phase,
            Phase::Idle | Phase::Answer | Phase::Asking | Phase::Teaching
        ) {
            self.start_listening();
        }
    }

    fn start_listening(&mut self) {
        if !self.voice_ready {
            trace("talk pressed but the speech model is not ready");
            self.status = "speech model is still loading…".into();
            return;
        }
        self.quiet();
        self.teach_by_voice = self.phase == Phase::Teaching;
        match Recorder::start() {
            Ok(r) => {
                trace("listening");
                self.recorder = Some(r);
                if !matches!(self.phase, Phase::Asking | Phase::Teaching) {
                    self.phase = Phase::Listening;
                }
                self.status = "listening…".into();
            }
            Err(e) => {
                trace(&format!("microphone failed: {e:#}"));
                self.status = format!("microphone: {e:#}");
            }
        }
    }

    fn stop_listening(&mut self) {
        let Some(rec) = self.recorder.take() else {
            return;
        };
        let audio = rec.stop();
        if self.phase == Phase::Listening {
            self.phase = Phase::Transcribing;
        }
        self.status = "…".into();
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
        self.quiet();
        self.task = task.clone();
        self.steps.clear();
        self.answer.clear();
        self.rated = None;
        self.details = false;
        self.phase = Phase::Working;
        self.status = "thinking…".into();

        let (ev_tx, ev_rx) = channel();
        self.events = Some(ev_rx);
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        let (root, model) = (PathBuf::from(&self.workspace), self.model.clone());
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
            self.phase = Phase::Working;
            self.status = if yes {
                "allowed; working…".into()
            } else {
                "refused; working…".into()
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
                self.rated = Some(rating);
                self.status = "saved for training".into();
            }
            Err(e) => self.status = format!("could not save: {e}"),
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
                "list_dir" => format!("📂 looked in {}", arg("path")),
                "read_file" => format!("📄 read {}", arg("path")),
                "write_file" => format!("✏ write {}", arg("path")),
                "run_command" => format!("⚙ run {}", arg("command")),
                other => format!("🔧 {other}"),
            };
            self.status = title.clone();
            self.steps.push(Step {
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
                Msg::Approval(action, reply) => {
                    self.say(&format!("May I {action}?"));
                    self.status = "say yes or no, or click".into();
                    self.approval = Some((action, reply));
                    self.phase = Phase::Asking;
                }
                Msg::Finished {
                    stop,
                    answer,
                    error,
                    log,
                } => {
                    self.approval = None;
                    self.last_log = Some(log).filter(|p| !p.as_os_str().is_empty());
                    self.answer = match (answer.trim(), error) {
                        (a, _) if !a.is_empty() => a.to_string(),
                        (_, Some(e)) => format!("I stopped: {e}"),
                        (_, None) => format!("I stopped without an answer ({stop:?})."),
                    };
                    let a = self.answer.clone();
                    self.say(&a);
                    self.phase = Phase::Answer;
                    self.shown_at = Instant::now();
                    self.status.clear();
                }
                Msg::Heard(text) => self.heard(text),
                Msg::Hotkey => {
                    trace("hotkey pressed");
                    self.talk();
                }
                Msg::VoiceError(e) => {
                    self.status = e;
                    if self.phase == Phase::Transcribing {
                        self.phase = Phase::Idle;
                    }
                }
                Msg::ModelReady(r) => {
                    trace(&format!(
                        "speech model loaded: {:?}",
                        r.as_ref().map(|_| ())
                    ));
                    self.voice_ready = r.is_ok();
                    if let Err(e) = r {
                        self.status = format!("voice off: {e}");
                    }
                }
            }
        }
    }

    fn heard(&mut self, text: String) {
        if text.is_empty() {
            self.status = "I didn't catch that".into();
            if self.phase == Phase::Transcribing {
                self.phase = Phase::Idle;
            }
            return;
        }
        if self.phase == Phase::Asking {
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
                self.status = format!("heard \"{text}\"; say yes or no");
            }
            return;
        }
        if self.teach_by_voice {
            self.teach_text = text;
            self.phase = Phase::Teaching;
            return;
        }
        self.run(text);
    }

    /// The window size each phase needs.
    fn wanted_size(&self, ui: &egui::Ui) -> Vec2 {
        match self.phase {
            Phase::Idle if self.hello_until.is_some() => Vec2::new(PILL_W, PILL_H),
            Phase::Idle => Vec2::splat(DOT),
            Phase::Listening | Phase::Transcribing | Phase::Working => Vec2::new(PILL_W, PILL_H),
            Phase::Asking => Vec2::new(CARD_W, 104.0),
            Phase::Answer | Phase::Teaching => {
                let galley = ui.fonts_mut(|f| {
                    f.layout(
                        self.answer.clone(),
                        egui::FontId::proportional(15.0),
                        Color32::WHITE,
                        CARD_W - 40.0,
                    )
                });
                let mut h = galley.size().y.min(260.0) + 100.0;
                if self.phase == Phase::Teaching {
                    h += 90.0;
                }
                if self.details {
                    h += (self.steps.len().max(1) as f32 * 24.0).min(220.0) + 16.0;
                }
                Vec2::new(CARD_W, h)
            }
        }
    }

    /// Resizes the window and keeps it at the bottom centre of the screen,
    /// unless the person has dragged it somewhere else.
    fn place(&mut self, ctx: &egui::Context, size: Vec2) {
        if (size - self.size).length() < 1.0 {
            return;
        }
        self.size = size;
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
        if self.dragged {
            return;
        }
        let screen = self.screen.or_else(|| {
            ctx.input(|i| i.viewport().monitor_size)
                .map(|s| egui::Rect::from_min_size(Pos2::ZERO, s))
        });
        if let Some(r) = screen {
            let pos = Pos2::new(
                r.left() + (r.width() - size.x) / 2.0,
                r.bottom() - size.y - 90.0,
            );
            ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(pos));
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

/// Dark, slightly see-through rounded background.
fn glass() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(22, 22, 28, 236))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(255, 255, 255, 36),
        ))
        .corner_radius(CornerRadius::same(22))
        .inner_margin(egui::Margin::symmetric(16, 10))
}

impl eframe::App for App {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0] // the window itself is invisible; only the pill is drawn
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain();
        if self.phase == Phase::Answer
            && !self.details
            && self.shown_at.elapsed() > ANSWER_FOR
            && !ui.ui_contains_pointer()
        {
            self.phase = Phase::Idle;
        }
        // Keep checking for the hotkey and animating; cheap for a window this small.
        let fast =
            self.recorder.is_some() || matches!(self.phase, Phase::Transcribing | Phase::Working);
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if fast { 50 } else { 150 }));

        let size = self.wanted_size(ui);
        let ctx = ui.ctx().clone();
        self.place(&ctx, size);
        ui.visuals_mut().override_text_color = Some(Color32::from_gray(235));

        if self.hello_until.is_some_and(|t| Instant::now() > t) {
            self.hello_until = None;
        }
        if self.phase == Phase::Idle && self.hello_until.is_none() {
            self.draw_dot(ui);
            return;
        }
        let resp = glass()
            .show(ui, |ui| {
                ui.set_min_size(size - Vec2::new(32.0, 20.0));
                match self.phase {
                    Phase::Idle => self.draw_hello(ui),
                    Phase::Listening | Phase::Transcribing | Phase::Working => self.draw_pill(ui),
                    Phase::Asking => self.draw_ask(ui),
                    _ => self.draw_card(ui),
                }
            })
            .response
            .interact(Sense::click_and_drag());
        if resp.drag_started() {
            self.dragged = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        resp.context_menu(|ui| self.menu(ui));
    }
}

impl App {
    fn draw_dot(&mut self, ui: &mut egui::Ui) {
        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(DOT), Sense::click_and_drag());
        let t = ui.input(|i| i.time) as f32;
        let breathe = 0.55 + 0.25 * (t * 1.6).sin();
        let r = if resp.hovered() { 11.0 } else { 8.0 };
        let p = ui.painter();
        p.circle_filled(
            rect.center(),
            r + 6.0,
            Color32::from_rgba_unmultiplied(22, 22, 28, 200),
        );
        p.circle_filled(
            rect.center(),
            r,
            Color32::from_rgba_unmultiplied(120, 170, 255, (breathe * 255.0) as u8),
        );
        if resp.drag_started() {
            self.dragged = true;
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        if resp.clicked() {
            self.talk();
        }
        resp.on_hover_text(format!("localhand · {}", self.status))
            .context_menu(|ui| self.menu(ui));
    }

    fn draw_hello(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            ui.label(RichText::new("●").color(Color32::from_rgb(120, 170, 255)));
            let how = if self._hotkeys.is_some() {
                "press ⌥Space to talk"
            } else {
                "click the dot to talk"
            };
            ui.label(RichText::new(format!("localhand is ready · {how}")).size(15.0));
        });
    }

    fn draw_pill(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            if self.phase == Phase::Listening {
                let levels = self
                    .recorder
                    .as_ref()
                    .map(|r| r.levels(28))
                    .unwrap_or_default();
                let (rect, _) = ui.allocate_exact_size(Vec2::new(150.0, 30.0), Sense::hover());
                let w = rect.width() / levels.len().max(1) as f32;
                for (i, l) in levels.iter().enumerate() {
                    let h = 3.0 + l * rect.height();
                    let x = rect.left() + i as f32 * w + w / 2.0;
                    ui.painter().line_segment(
                        [
                            Pos2::new(x, rect.center().y - h / 2.0),
                            Pos2::new(x, rect.center().y + h / 2.0),
                        ],
                        Stroke::new(w * 0.6, Color32::from_rgb(120, 170, 255)),
                    );
                }
                ui.label("Listening…");
                if ui.button("Send").clicked() {
                    self.stop_listening();
                }
            } else {
                ui.spinner();
                let text = if self.phase == Phase::Transcribing {
                    "…".to_string()
                } else {
                    self.status.clone()
                };
                ui.add(egui::Label::new(text).truncate());
            }
        });
    }

    fn draw_ask(&mut self, ui: &mut egui::Ui) {
        let action = self
            .approval
            .as_ref()
            .map(|a| a.0.clone())
            .unwrap_or_default();
        ui.label(
            RichText::new(format!("May I {action}?"))
                .strong()
                .size(15.0),
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("✅ Yes").clicked() {
                self.answer_approval(true);
            }
            if ui.button("🚫 No").clicked() {
                self.answer_approval(false);
            }
            let listen = if self.recorder.is_some() {
                "⏹ Done"
            } else {
                "🎙 Say it"
            };
            if ui.button(listen).clicked() {
                self.talk();
            }
            ui.label(RichText::new(&self.status).weak().small());
        });
    }

    fn draw_card(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add(
                egui::Label::new(RichText::new(format!("“{}”", self.task)).weak().small())
                    .truncate(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("✕").clicked() {
                    self.quiet();
                    self.phase = Phase::Idle;
                }
            });
        });
        egui::ScrollArea::vertical()
            .max_height(260.0)
            .show(ui, |ui| {
                ui.label(RichText::new(&self.answer).size(15.0));
            });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let can_rate = self.rated.is_none() && self.last_log.is_some();
            if ui
                .add_enabled(can_rate, egui::Button::new("👍"))
                .on_hover_text("good answer: keep it for training")
                .clicked()
            {
                self.feedback("up", None);
            }
            if ui
                .add_enabled(can_rate, egui::Button::new("👎"))
                .on_hover_text("not a good answer")
                .clicked()
            {
                self.feedback("down", None);
            }
            if ui
                .add_enabled(self.last_log.is_some(), egui::Button::new("Teach it"))
                .on_hover_text("say or type the answer you wanted")
                .clicked()
            {
                self.teach_text = self.answer.clone();
                self.phase = Phase::Teaching;
            }
            if ui
                .button(if self.details {
                    "Details ▾"
                } else {
                    "Details ▸"
                })
                .clicked()
            {
                self.details = !self.details;
            }
            if self
                .speaking
                .as_mut()
                .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
                && ui.button("🔇").clicked()
            {
                self.quiet();
            }
            ui.label(RichText::new(&self.status).weak().small());
        });
        if self.phase == Phase::Teaching {
            ui.add(
                egui::TextEdit::multiline(&mut self.teach_text)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
            ui.horizontal(|ui| {
                if ui.button("Save as the right answer").clicked()
                    && !self.teach_text.trim().is_empty()
                {
                    let c = self.teach_text.trim().to_string();
                    self.feedback("down", Some(c));
                    self.phase = Phase::Answer;
                    self.shown_at = Instant::now();
                }
                let listen = if self.recorder.is_some() {
                    "⏹ Done"
                } else {
                    "🎙 Say it"
                };
                if ui.button(listen).clicked() {
                    self.talk();
                }
            });
        }
        if self.details {
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("steps")
                .max_height(220.0)
                .show(ui, |ui| {
                    if self.steps.is_empty() {
                        ui.label(RichText::new("answered without using any tools").weak());
                    }
                    for (i, s) in self.steps.iter().enumerate() {
                        let mut t = RichText::new(&s.title);
                        if s.refused {
                            t = t.strikethrough();
                        }
                        egui::CollapsingHeader::new(t)
                            .id_salt(("step", i))
                            .show(ui, |ui| {
                                let mut d = s.detail.as_str();
                                ui.add(
                                    egui::TextEdit::multiline(&mut d)
                                        .code_editor()
                                        .desired_rows(3)
                                        .desired_width(f32::INFINITY),
                                );
                            });
                    }
                });
        }
    }

    /// Right-click menu: settings and quit.
    fn menu(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("localhand").strong());
        ui.label(
            RichText::new("⌥Space to talk · right-click for this menu")
                .weak()
                .small(),
        );
        ui.separator();
        ui.checkbox(&mut self.speak_answers, "Speak answers");
        ui.horizontal(|ui| {
            ui.label("Folder");
            ui.text_edit_singleline(&mut self.workspace);
        });
        ui.horizontal(|ui| {
            ui.label("Model");
            ui.text_edit_singleline(&mut self.model);
        });
        if self.last_log.is_some()
            && self.phase == Phase::Idle
            && ui.button("Show last answer").clicked()
        {
            self.phase = Phase::Answer;
            self.shown_at = Instant::now();
            ui.close();
        }
        if self.dragged && ui.button("Move back to the bottom").clicked() {
            self.dragged = false;
            self.size = Vec2::ZERO; // forces a re-place
            ui.close();
        }
        ui.separator();
        if ui.button("Quit localhand").clicked() {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}
