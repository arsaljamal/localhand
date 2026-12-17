//! Drawing the pill. Everything here is a function of `View`, so each screen
//! can be rendered to an image in tests and checked by eye.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Shadow,
    Stroke, Vec2,
};

/// The size of the (invisible) window the pill lives in. It never changes;
/// clicks outside the drawn content pass through to the apps below.
pub const WINDOW: Vec2 = Vec2::new(680.0, 460.0);
const BOTTOM_GAP: f32 = 18.0;
const CARD_W: f32 = 520.0;

const BLUE: Color32 = Color32::from_rgb(92, 148, 255);
const VIOLET: Color32 = Color32::from_rgb(176, 112, 255);
const TEXT: Color32 = Color32::from_rgb(240, 240, 245);
const DIM: Color32 = Color32::from_rgb(160, 162, 175);
const GLASS: Color32 = Color32::from_rgba_premultiplied(17, 17, 22, 236);

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase {
    Idle,
    Hello,
    Listening,
    Transcribing,
    Working,
    Asking,
    Answer,
    Teaching,
}

pub struct Step {
    pub title: String,
    pub detail: String,
    pub refused: bool,
}

/// What the pill shows.
pub struct View {
    pub phase: Phase,
    pub status: String,
    pub task: String,
    pub answer: String,
    pub action: String,
    pub levels: Vec<f32>,
    pub steps: Vec<Step>,
    pub details: bool,
    pub rated: Option<&'static str>,
    pub can_rate: bool,
    pub teach_text: String,
    pub speaking: bool,
    /// Recording a yes/no or a correction (not a new task).
    pub mic_on: bool,
    pub hotkey: bool,
    pub speak_answers: bool,
    pub workspace: String,
    pub model: String,
    /// The activity journal is on (a small green light on the dot).
    pub observing: bool,
    /// Seconds since start, for animation.
    pub time: f32,
}

impl Default for View {
    fn default() -> Self {
        View {
            phase: Phase::Idle,
            status: String::new(),
            task: String::new(),
            answer: String::new(),
            action: String::new(),
            levels: vec![],
            steps: vec![],
            details: false,
            rated: None,
            can_rate: true,
            teach_text: String::new(),
            speaking: false,
            mic_on: false,
            hotkey: true,
            speak_answers: true,
            workspace: String::new(),
            model: String::new(),
            observing: false,
            time: 0.0,
        }
    }
}

/// What the person did this frame.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Action {
    Talk,
    Allow,
    Deny,
    Up,
    Down,
    Teach,
    SaveTeach,
    Details,
    Close,
    Quiet,
    Quit,
    DragStart,
    ForgetToday,
}

/// Sets sizes and colours once at start.
/// Uses the Mac's own fonts: San Francisco for text, Apple Symbols for signs
/// such as ⌥, SF Mono for commands. egui's built-in font has none of those
/// symbols and would draw empty boxes.
fn fonts(ctx: &egui::Context) {
    let mut defs = egui::FontDefinitions::default();
    let mut add = |name: &str, path: &str, family: egui::FontFamily, first: bool| {
        if let Ok(bytes) = std::fs::read(path) {
            defs.font_data.insert(
                name.into(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            let list = defs.families.entry(family).or_default();
            if first {
                list.insert(0, name.into());
            } else {
                list.push(name.into());
            }
        }
    };
    add(
        "sf",
        "/System/Library/Fonts/SFNS.ttf",
        egui::FontFamily::Proportional,
        true,
    );
    add(
        "sfmono",
        "/System/Library/Fonts/SFNSMono.ttf",
        egui::FontFamily::Monospace,
        true,
    );
    add(
        "symbols",
        "/System/Library/Fonts/Apple Symbols.ttf",
        egui::FontFamily::Proportional,
        false,
    );
    add(
        "symbols-mono",
        "/System/Library/Fonts/Apple Symbols.ttf",
        egui::FontFamily::Monospace,
        false,
    );
    ctx.set_fonts(defs);
}

pub fn style(ctx: &egui::Context) {
    fonts(ctx);
    ctx.global_style_mut(|s| {
        s.visuals = egui::Visuals::dark();
        s.visuals.override_text_color = Some(TEXT);
        s.visuals.widgets.inactive.weak_bg_fill = Color32::from_white_alpha(14);
        s.visuals.widgets.inactive.corner_radius = CornerRadius::same(10);
        s.visuals.widgets.hovered.weak_bg_fill = Color32::from_white_alpha(30);
        s.visuals.widgets.hovered.corner_radius = CornerRadius::same(10);
        s.visuals.widgets.active.corner_radius = CornerRadius::same(10);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(15.0));
        s.text_styles
            .insert(egui::TextStyle::Button, FontId::proportional(14.5));
        s.text_styles
            .insert(egui::TextStyle::Small, FontId::proportional(12.5));
    });
}

/// Draws the pill for this phase at the bottom centre of the window. Returns
/// what was clicked and the area that is drawn (everything else lets clicks through).
pub fn draw(ctx: &egui::Context, v: &mut View) -> (Vec<Action>, Rect) {
    let mut actions = vec![];
    let area = egui::Area::new(egui::Id::unique("localhand-pill"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -BOTTOM_GAP))
        .order(egui::Order::Foreground)
        .sense(Sense::click_and_drag())
        .show(ctx, |ui| match v.phase {
            Phase::Idle => idle(ui, v, &mut actions),
            Phase::Hello => pill(ui, |ui| {
                orb(ui, 13.0, v.time, 0.6);
                ui.label(RichText::new("localhand is ready").strong());
                let how = if v.hotkey {
                    "press ⌥Space and speak"
                } else {
                    "click the dot and speak"
                };
                ui.label(RichText::new(how).color(DIM));
            }),
            Phase::Listening => pill(ui, |ui| {
                orb(ui, 13.0, v.time, 1.0);
                wave(ui, &v.levels);
                ui.label("Listening…");
                if ui.button("Send").clicked() {
                    actions.push(Action::Talk);
                }
            }),
            Phase::Transcribing | Phase::Working => pill(ui, |ui| {
                orb(ui, 13.0, v.time * 2.5, 0.8);
                let text = if v.phase == Phase::Transcribing {
                    "Got it…"
                } else {
                    v.status.as_str()
                };
                ui.add(egui::Label::new(RichText::new(text)).truncate());
            }),
            Phase::Asking => card(ui, CARD_W, |ui| ask(ui, v, &mut actions)),
            Phase::Answer | Phase::Teaching => card(ui, CARD_W, |ui| answer(ui, v, &mut actions)),
        });
    let rect = area.response.rect;
    let resp = area.response;
    if resp.drag_started() {
        actions.push(Action::DragStart);
    }
    resp.context_menu(|ui| menu(ui, v, &mut actions));
    (actions, rect)
}

fn glass(radius: u8, margin: Margin) -> egui::Frame {
    egui::Frame::new()
        .fill(GLASS)
        .stroke(Stroke::new(1.0, Color32::from_white_alpha(26)))
        .corner_radius(CornerRadius::same(radius))
        .shadow(Shadow {
            offset: [0, 10],
            blur: 30,
            spread: 0,
            color: Color32::from_black_alpha(120),
        })
        .inner_margin(margin)
}

fn pill(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    glass(30, Margin::symmetric(18, 12)).show(ui, |ui| {
        ui.set_min_height(36.0);
        ui.set_max_width(CARD_W);
        ui.horizontal_centered(add);
    });
}

fn card(ui: &mut egui::Ui, width: f32, add: impl FnOnce(&mut egui::Ui)) {
    glass(20, Margin::same(18)).show(ui, |ui| {
        ui.set_width(width);
        add(ui);
    });
}

/// The resting dot: a small glowing orb, nothing else.
fn idle(ui: &mut egui::Ui, v: &View, actions: &mut Vec<Action>) {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(46.0), Sense::click());
    let hover = resp.hovered();
    let p = ui.painter();
    p.circle_filled(rect.center(), 19.0, GLASS);
    p.circle_stroke(
        rect.center(),
        19.0,
        Stroke::new(1.0, Color32::from_white_alpha(30)),
    );
    paint_orb(
        p,
        rect.center(),
        if hover { 10.0 } else { 8.5 },
        v.time,
        0.5,
    );
    if v.observing {
        let at = rect.center() + Vec2::new(13.0, 13.0);
        p.circle_filled(at, 4.5, GLASS);
        p.circle_filled(at, 3.0, Color32::from_rgb(80, 220, 120));
    }
    if resp.clicked() {
        actions.push(Action::Talk);
    }
    let how = if v.hotkey {
        "⌥Space or click to talk"
    } else {
        "click to talk"
    };
    resp.on_hover_text(format!("localhand · {how}"));
}

/// A glowing blue-violet orb; `energy` (0..1) makes it brighter and busier.
fn orb(ui: &mut egui::Ui, r: f32, t: f32, energy: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(r * 2.6), Sense::hover());
    paint_orb(ui.painter(), rect.center(), r, t, energy);
}

fn paint_orb(p: &egui::Painter, c: Pos2, r: f32, t: f32, energy: f32) {
    let pulse = 1.0 + 0.08 * energy * (t * 3.0).sin();
    for i in (1..=5).rev() {
        let a = (energy * 26.0 / i as f32) as u8;
        p.circle_filled(c, r * pulse * (1.0 + i as f32 * 0.16), with_alpha(BLUE, a));
    }
    p.circle_filled(c, r * pulse, BLUE);
    let swirl = Vec2::angled(t * (0.8 + energy)) * r * 0.35;
    p.circle_filled(c + swirl, r * pulse * 0.72, VIOLET);
    p.circle_filled(
        c - swirl * 0.6,
        r * pulse * 0.42,
        Color32::from_rgb(130, 210, 255),
    );
    p.circle_filled(
        c + Vec2::new(-r * 0.3, -r * 0.35),
        r * 0.22,
        Color32::from_white_alpha(150),
    );
}

fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn wave(ui: &mut egui::Ui, levels: &[f32]) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(170.0, 30.0), Sense::hover());
    let n = levels.len().max(1);
    let w = rect.width() / n as f32;
    for (i, l) in levels.iter().enumerate() {
        let h = 4.0 + l.clamp(0.0, 1.0) * (rect.height() - 4.0);
        let x = rect.left() + i as f32 * w + w / 2.0;
        let col = lerp(BLUE, VIOLET, i as f32 / n as f32);
        let bar = Rect::from_center_size(
            Pos2::new(x, rect.center().y),
            Vec2::new((w * 0.55).max(2.0), h),
        );
        ui.painter().rect_filled(bar, CornerRadius::same(2), col);
    }
}

fn lerp(a: Color32, b: Color32, t: f32) -> Color32 {
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

fn primary(text: &str) -> egui::Button<'_> {
    egui::Button::new(RichText::new(text).color(Color32::WHITE).strong())
        .fill(BLUE)
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(96.0, 34.0))
}

fn secondary(text: &str) -> egui::Button<'_> {
    egui::Button::new(text)
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(84.0, 34.0))
}

fn ask(ui: &mut egui::Ui, v: &View, actions: &mut Vec<Action>) {
    ui.horizontal(|ui| {
        orb(ui, 9.0, v.time, 0.7);
        ui.label(RichText::new("localhand wants to").color(DIM));
    });
    let (verb, what) = v.action.split_once(": ").unwrap_or(("", v.action.as_str()));
    let shown = if verb.is_empty() {
        v.action.clone()
    } else {
        format!("{verb}:")
    };
    ui.label(RichText::new(shown).size(17.0).strong());
    if !verb.is_empty() {
        egui::Frame::new()
            .fill(Color32::from_white_alpha(10))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(what).monospace().size(13.5));
            });
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.add(primary("Allow")).clicked() {
            actions.push(Action::Allow);
        }
        if ui.add(secondary("Deny")).clicked() {
            actions.push(Action::Deny);
        }
        let mic = if v.mic_on { "Done" } else { "Say yes or no" };
        if ui.add(secondary(mic)).clicked() {
            actions.push(Action::Talk);
        }
    });
    if !v.status.is_empty() {
        ui.label(RichText::new(&v.status).small().color(DIM));
    }
}

fn answer(ui: &mut egui::Ui, v: &mut View, actions: &mut Vec<Action>) {
    ui.horizontal(|ui| {
        orb(ui, 8.0, v.time, 0.4);
        ui.add(
            egui::Label::new(RichText::new(format!("“{}”", v.task)).color(DIM).small()).truncate(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(egui::Button::new("×").frame(false))
                .on_hover_text("close")
                .clicked()
            {
                actions.push(Action::Close);
            }
            if v.speaking
                && ui
                    .add(egui::Button::new("Stop voice").frame(false))
                    .on_hover_text("stop speaking")
                    .clicked()
            {
                actions.push(Action::Quiet);
            }
        });
    });
    egui::ScrollArea::vertical()
        .max_height(220.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.label(RichText::new(&v.answer).size(16.0));
        });
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let rate = v.can_rate && v.rated.is_none();
        let up = if v.rated == Some("up") {
            "Helpful · saved"
        } else {
            "Helpful"
        };
        if ui
            .add_enabled(rate, secondary(up).min_size(Vec2::new(44.0, 30.0)))
            .on_hover_text("good answer")
            .clicked()
        {
            actions.push(Action::Up);
        }
        if ui
            .add_enabled(
                rate,
                secondary(if v.rated == Some("down") {
                    "Not helpful · saved"
                } else {
                    "Not helpful"
                })
                .min_size(Vec2::new(0.0, 30.0)),
            )
            .on_hover_text("not good")
            .clicked()
        {
            actions.push(Action::Down);
        }
        if ui
            .add_enabled(
                v.can_rate,
                secondary("Teach it").min_size(Vec2::new(0.0, 30.0)),
            )
            .on_hover_text("say or type the answer you wanted")
            .clicked()
        {
            actions.push(Action::Teach);
        }
        let d = if v.details {
            "Steps ▾"
        } else {
            format!("Steps ({}) ▸", v.steps.len()).leak()
        };
        if ui
            .add(secondary(d).min_size(Vec2::new(0.0, 30.0)))
            .clicked()
        {
            actions.push(Action::Details);
        }
    });
    if v.phase == Phase::Teaching {
        let wanted = ui.label(RichText::new("The answer you wanted:").small().color(DIM));
        ui.add(
            egui::TextEdit::multiline(&mut v.teach_text)
                .desired_rows(2)
                .desired_width(f32::INFINITY),
        )
        .labelled_by(wanted.id);
        ui.horizontal(|ui| {
            if ui.add(primary("Save")).clicked() {
                actions.push(Action::SaveTeach);
            }
            let mic = if v.mic_on { "Done" } else { "Say it" };
            if ui.add(secondary(mic)).clicked() {
                actions.push(Action::Talk);
            }
        });
    }
    if v.details {
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("steps")
            .max_height(150.0)
            .show(ui, |ui| {
                if v.steps.is_empty() {
                    ui.label(
                        RichText::new("Answered without looking at anything.")
                            .small()
                            .color(DIM),
                    );
                }
                for (i, s) in v.steps.iter().enumerate() {
                    let mut t = RichText::new(&s.title).small();
                    if s.refused {
                        t = t.strikethrough().color(DIM);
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
    if !v.status.is_empty() {
        ui.label(RichText::new(&v.status).small().color(DIM));
    }
}

fn menu(ui: &mut egui::Ui, v: &mut View, actions: &mut Vec<Action>) {
    ui.label(RichText::new("localhand").strong());
    ui.label(
        RichText::new("⌥Space to talk · drag to move")
            .small()
            .color(DIM),
    );
    ui.separator();
    ui.checkbox(&mut v.speak_answers, "Speak answers");
    ui.checkbox(&mut v.observing, "Observe my activity (stays on this Mac)")
        .on_hover_text("Personal activity feeds memory; work activity is kept apart, never trained on, deleted after 30 days.");
    if ui.button("Forget today's activity").clicked() {
        actions.push(Action::ForgetToday);
    }
    ui.horizontal(|ui| {
        ui.label("Folder");
        ui.text_edit_singleline(&mut v.workspace);
    });
    ui.horizontal(|ui| {
        ui.label("Model");
        ui.text_edit_singleline(&mut v.model);
    });
    ui.separator();
    if ui.button("Quit localhand").clicked() {
        actions.push(Action::Quit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;

    /// Renders one phase over a mock desktop and saves it as a PNG under
    /// target/pill-shots, so the look can be checked by eye.
    fn shot(name: &str, mut v: View) -> Rect {
        let rect = std::cell::Cell::new(Rect::NOTHING);
        let mut harness = Harness::builder()
            .with_size(WINDOW)
            .with_pixels_per_point(2.0)
            .build_ui(|ui| {
                style(ui.ctx());
                let r = ui.max_rect();
                ui.painter()
                    .rect_filled(r, 0.0, Color32::from_rgb(58, 74, 98)); // a desktop behind the window
                ui.painter().text(
                    r.left_top() + Vec2::splat(20.0),
                    Align2::LEFT_TOP,
                    "Desktop behind the pill",
                    FontId::proportional(18.0),
                    Color32::from_gray(200),
                );
                rect.set(draw(ui.ctx(), &mut v).1);
            });
        harness.run();
        let img = harness.render().expect("render");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/pill-shots");
        std::fs::create_dir_all(&dir).unwrap();
        img.save(dir.join(format!("{name}.png"))).unwrap();
        drop(harness);
        rect.get()
    }

    fn base(phase: Phase) -> View {
        View {
            phase,
            time: 0.7,
            levels: (0..28)
                .map(|i| ((i as f32 * 0.7).sin() * 0.5 + 0.5) * 0.8)
                .collect(),
            ..View::default()
        }
    }

    #[test]
    fn every_phase_renders_inside_the_window() {
        let mut working = base(Phase::Working);
        working.status = "Reading grasp/README.md".into();
        let mut asking = base(Phase::Asking);
        asking.action = "run: git -C aisle status --short".into();
        let mut answer = base(Phase::Answer);
        answer.task = "what am I working on in my projects?".into();
        answer.answer = "You have three active projects: localhand (a voice assistant in Rust, last change today), repovet (a repo safety checker, v0.1 merged) and grasp (review for coding agents). aisle has uncommitted changes in ops/.".into();
        answer.speaking = true;
        let mut details = base(Phase::Answer);
        details.task = "what is in my notes?".into();
        details.answer = "Your notes list three tasks; the most urgent is sending the visa documents by Friday (from notes/todo.txt).".into();
        details.details = true;
        details.steps = vec![
            Step {
                title: "Looked in notes".into(),
                detail: "todo.txt".into(),
                refused: false,
            },
            Step {
                title: "Read notes/todo.txt".into(),
                detail: "URGENT: send visa documents by Friday".into(),
                refused: false,
            },
        ];
        let mut teach = base(Phase::Teaching);
        teach.task = "hello".into();
        teach.answer = "Hello! How can I help?".into();
        teach.teach_text = "Hi Arsal, what should we work on?".into();

        for (name, v) in [
            (
                "1-idle",
                View {
                    observing: true,
                    ..base(Phase::Idle)
                },
            ),
            ("2-hello", base(Phase::Hello)),
            ("3-listening", base(Phase::Listening)),
            ("4-working", working),
            ("5-asking", asking),
            ("6-answer", answer),
            ("7-details", details),
            ("8-teaching", teach),
        ] {
            let r = shot(name, v);
            let window = Rect::from_min_size(Pos2::ZERO, WINDOW);
            assert!(
                window.contains_rect(r),
                "{name}: content {r:?} spills out of the window"
            );
            assert!(
                r.width() > 20.0 && r.height() > 20.0,
                "{name}: nothing drawn"
            );
        }
    }
}
