//! localhand desktop: talk to localhand, watch each step, approve or refuse
//! actions with a click or by saying yes or no. Everything runs on this
//! computer: the model (Ollama), speech to text (Whisper) and the voice (`say`).

use eframe::egui;
use localhand::agent::{self, Limits, Stop};
use localhand::log::Log;
use localhand::model::Ollama;
use localhand::tools::{Approver, Tools};
use localhand::voice::{self, Recorder, Transcriber};
use serde_json::Value;
use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("localhand")
            .with_inner_size([760.0, 820.0]),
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
        log: String,
    },
    Heard(String),
    VoiceError(String),
    ModelReady(Result<(), String>),
}

/// One line in the conversation.
enum Item {
    You(String),
    Thought(String),
    Step {
        title: String,
        detail: String,
        refused: bool,
        failed: bool,
    },
    Answer(String),
    Note(String),
}

struct App {
    ctx: egui::Context,
    workspace: String,
    model: String,
    input: String,
    items: Vec<Item>,
    running: bool,
    approval: Option<(String, Sender<bool>)>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    events: Option<Receiver<Value>>,
    recorder: Option<Recorder>,
    transcriber: Arc<Mutex<Option<Transcriber>>>,
    voice_status: String,
    transcribing: bool,
    send_after_speaking: bool,
    speak_answers: bool,
    speaking: Option<Child>,
}

impl App {
    fn new(ctx: egui::Context) -> App {
        let (tx, rx) = channel();
        let transcriber = Arc::new(Mutex::new(None));
        // Load the speech model in the background; it takes a second or two.
        let (slot, done, c) = (transcriber.clone(), tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = Transcriber::load(&voice::default_model_path())
                .map(|t| *slot.lock().unwrap() = Some(t));
            let _ = done.send(Msg::ModelReady(r.map_err(|e| format!("{e:#}"))));
            c.request_repaint();
        });
        // Opened from Finder the current folder is "/", so start in ~/localhand.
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
        let workspace = workspace.display().to_string();
        App {
            ctx,
            workspace,
            model: "qwen3:8b".into(),
            input: String::new(),
            items: vec![Item::Note(
                "Type or press Talk. I read freely, but I ask before writing files or running commands.".into(),
            )],
            running: false,
            approval: None,
            tx,
            rx,
            events: None,
            recorder: None,
            transcriber,
            voice_status: "loading speech model…".into(),
            transcribing: false,
            send_after_speaking: true,
            speak_answers: true,
            speaking: None,
        }
    }

    fn say(&mut self, text: &str) {
        self.stop_speaking();
        if self.speak_answers {
            self.speaking = voice::speak(text);
        }
    }

    fn stop_speaking(&mut self) {
        if let Some(mut c) = self.speaking.take() {
            let _ = c.kill();
        }
    }

    fn send(&mut self) {
        let task = self.input.trim().to_string();
        if task.is_empty() || self.running {
            return;
        }
        self.input.clear();
        self.stop_speaking();
        self.items.push(Item::You(task.clone()));
        self.running = true;

        let (ev_tx, ev_rx) = channel();
        self.events = Some(ev_rx);
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        let (root, model) = (PathBuf::from(&self.workspace), self.model.clone());
        std::thread::spawn(move || {
            let finish = |stop, answer: String, error: Option<String>, log: String| {
                let _ = tx.send(Msg::Finished {
                    stop,
                    answer,
                    error,
                    log,
                });
                ctx.request_repaint();
            };
            let log = match Log::create(&root) {
                Ok(l) => l.with_sink(ev_tx),
                Err(e) => {
                    return finish(
                        Stop::ModelError,
                        String::new(),
                        Some(format!("cannot write the run log: {e}")),
                        String::new(),
                    );
                }
            };
            let mut log = log;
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
            finish(r.stop, r.answer, r.error, log.path().display().to_string());
        });
    }

    fn toggle_recording(&mut self) {
        if let Some(rec) = self.recorder.take() {
            let audio = rec.stop();
            self.transcribing = true;
            self.voice_status = "turning speech into text…".into();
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
            return;
        }
        self.stop_speaking();
        match Recorder::start() {
            Ok(r) => {
                self.recorder = Some(r);
                self.voice_status = "listening… press Stop when you are done".into();
            }
            Err(e) => {
                self.voice_status = format!(
                    "microphone: {e:#} (allow microphone access for this app or Terminal in System Settings → Privacy & Security)"
                )
            }
        }
    }

    fn answer_approval(&mut self, yes: bool) {
        if let Some((action, reply)) = self.approval.take() {
            let _ = reply.send(yes);
            self.items.push(Item::Note(format!(
                "{} {action}",
                if yes {
                    "✅ You allowed:"
                } else {
                    "🚫 You refused:"
                }
            )));
        }
    }

    fn drain(&mut self) {
        while let Some(Ok(ev)) = self.events.as_ref().map(|r| r.try_recv()) {
            self.on_event(&ev);
        }
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Approval(action, reply) => {
                    self.say(&format!("May I {action}? Say yes or no, or click."));
                    self.approval = Some((action, reply));
                }
                Msg::Finished {
                    stop,
                    answer,
                    error,
                    log,
                } => {
                    self.running = false;
                    self.approval = None;
                    if !answer.trim().is_empty() {
                        let a = answer.trim().to_string();
                        self.say(&a);
                        self.items.push(Item::Answer(a));
                    }
                    let mut note = format!("stopped: {stop:?}");
                    if let Some(e) = error {
                        note.push_str(&format!(" · {e}"));
                    }
                    if !log.is_empty() {
                        note.push_str(&format!(" · log: {log}"));
                    }
                    self.items.push(Item::Note(note));
                }
                Msg::Heard(text) => {
                    self.transcribing = false;
                    self.voice_status = "ready".into();
                    if text.is_empty() {
                        self.voice_status = "I did not catch that; try again".into();
                    } else if self.approval.is_some() {
                        let t = text.to_lowercase();
                        if t.contains("yes")
                            || t.contains("allow")
                            || t.contains("go ahead")
                            || t.contains("okay")
                        {
                            self.answer_approval(true);
                        } else if t.contains("no")
                            || t.contains("stop")
                            || t.contains("deny")
                            || t.contains("don't")
                        {
                            self.answer_approval(false);
                        } else {
                            self.voice_status = format!("heard \"{text}\"; say yes or no");
                        }
                    } else {
                        self.input = text;
                        if self.send_after_speaking {
                            self.send();
                        }
                    }
                }
                Msg::VoiceError(e) => {
                    self.transcribing = false;
                    self.voice_status = e;
                }
                Msg::ModelReady(r) => {
                    self.voice_status = match r {
                        Ok(()) => "ready".into(),
                        Err(e) => format!("voice off: {e}"),
                    }
                }
            }
        }
    }

    fn on_event(&mut self, ev: &Value) {
        let s = |k: &str| ev.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        match ev.get("kind").and_then(|k| k.as_str()) {
            Some("model") => {
                let has_calls = ev
                    .get("tool_calls")
                    .and_then(|c| c.as_array())
                    .is_some_and(|c| !c.is_empty());
                let text = s("content");
                if has_calls && !text.trim().is_empty() {
                    self.items.push(Item::Thought(text.trim().to_string()));
                }
            }
            Some("tool") => {
                let args = ev.get("args").cloned().unwrap_or(Value::Null);
                let arg = |k: &str| {
                    args.get(k)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string()
                };
                let title = match s("name").as_str() {
                    "list_dir" => format!("📂 looked in {}", arg("path")),
                    "read_file" => format!("📄 read {}", arg("path")),
                    "write_file" => format!("✏️ write {}", arg("path")),
                    "run_command" => format!("⚙️ run {}", arg("command")),
                    other => format!("🔧 {other}"),
                };
                let refused = ev.get("denied").and_then(|d| d.as_bool()).unwrap_or(false);
                let failed = ev
                    .get("is_error")
                    .and_then(|d| d.as_bool())
                    .unwrap_or(false);
                self.items.push(Item::Step {
                    title,
                    detail: s("result"),
                    refused,
                    failed,
                });
            }
            _ => {}
        }
    }
}

/// Asks the person in the window, and waits for the click or the spoken answer.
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
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain();
        if self.recorder.is_some() || self.running || self.transcribing {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(200));
        }

        egui::Panel::top("settings").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading("localhand");
                ui.label(egui::RichText::new("everything runs on this Mac").weak());
            });
            ui.horizontal(|ui| {
                ui.label("Folder");
                ui.add_enabled(
                    !self.running,
                    egui::TextEdit::singleline(&mut self.workspace).desired_width(420.0),
                );
                ui.label("Model");
                ui.add_enabled(
                    !self.running,
                    egui::TextEdit::singleline(&mut self.model).desired_width(110.0),
                );
            });
            ui.add_space(4.0);
        });

        egui::Panel::bottom("input").show(ui, |ui| {
            ui.add_space(6.0);
            if let Some((action, _)) = &self.approval {
                let action = action.clone();
                egui::Frame::group(ui.style())
                    .fill(ui.visuals().warn_fg_color.gamma_multiply(0.12))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("localhand wants to {action}")).strong(),
                        );
                        ui.horizontal(|ui| {
                            if ui.button("✅ Allow").clicked() {
                                self.answer_approval(true);
                            }
                            if ui.button("🚫 Deny").clicked() {
                                self.answer_approval(false);
                            }
                            ui.label(egui::RichText::new("or press Talk and say yes or no").weak());
                        });
                    });
                ui.add_space(6.0);
            }
            ui.horizontal(|ui| {
                let talk = if self.recorder.is_some() {
                    "⏹ Stop"
                } else {
                    "🎙 Talk"
                };
                let can_talk = !self.transcribing && self.voice_status != "loading speech model…";
                if ui
                    .add_enabled(
                        can_talk,
                        egui::Button::new(talk).min_size(egui::vec2(84.0, 34.0)),
                    )
                    .clicked()
                {
                    self.toggle_recording();
                }
                let edit = ui.add_enabled(
                    !self.running,
                    egui::TextEdit::singleline(&mut self.input)
                        .hint_text("Ask localhand to do something…")
                        .desired_width(470.0),
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui
                    .add_enabled(!self.running, egui::Button::new("Send"))
                    .clicked()
                    || enter
                {
                    self.send();
                }
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.send_after_speaking, "Send after I speak");
                if ui
                    .checkbox(&mut self.speak_answers, "Speak answers")
                    .changed()
                    && !self.speak_answers
                {
                    self.stop_speaking();
                }
                if self
                    .speaking
                    .as_mut()
                    .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
                    && ui.button("🔇 Quiet").clicked()
                {
                    self.stop_speaking();
                }
                let status = if self.running {
                    "working…".to_string()
                } else {
                    format!("voice: {}", self.voice_status)
                };
                ui.label(egui::RichText::new(status).weak());
            });
            ui.add_space(6.0);
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for (i, item) in self.items.iter().enumerate() {
                        match item {
                            Item::You(t) => {
                                ui.add_space(8.0);
                                ui.label(egui::RichText::new(format!("You: {t}")).strong());
                            }
                            Item::Thought(t) => {
                                ui.label(egui::RichText::new(t).italics().weak());
                            }
                            Item::Step {
                                title,
                                detail,
                                refused,
                                failed,
                            } => {
                                let mut text = egui::RichText::new(title);
                                if *refused {
                                    text = text.strikethrough();
                                } else if *failed {
                                    text = text.color(ui.visuals().warn_fg_color);
                                }
                                egui::CollapsingHeader::new(text).id_salt(("step", i)).show(
                                    ui,
                                    |ui| {
                                        let mut d = detail.as_str();
                                        ui.add(
                                            egui::TextEdit::multiline(&mut d)
                                                .code_editor()
                                                .desired_rows(3)
                                                .desired_width(f32::INFINITY),
                                        );
                                    },
                                );
                            }
                            Item::Answer(t) => {
                                ui.add_space(4.0);
                                egui::Frame::group(ui.style()).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(egui::RichText::new(t).size(15.0));
                                });
                            }
                            Item::Note(t) => {
                                ui.label(egui::RichText::new(t).small().weak());
                            }
                        }
                    }
                });
        });
    }
}
