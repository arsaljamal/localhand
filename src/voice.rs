//! Voice, all on this computer: the microphone through cpal, speech to text
//! with Whisper (whisper.cpp), and spoken answers with macOS `say`.

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Words to expect, so Whisper spells them right.
const VOCABULARY: &str = "Claude, localhand, repovet, grasp, aisle, Drill Down, Rust, Go, GitHub, LinkedIn, Ollama, Qwen, Arsal.";

/// Whisper wants 16 kHz mono audio.
pub const WHISPER_RATE: u32 = 16_000;

/// Where the speech model lives: ~/.localhand/models/ggml-base.en.bin.
pub fn default_model_path() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".localhand/models/ggml-base.en.bin")
}

/// Records from the default microphone until stopped.
pub struct Recorder {
    stream: Option<cpal::Stream>,
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
}

impl Recorder {
    pub fn start() -> Result<Recorder> {
        let device = cpal::default_host()
            .default_input_device()
            .context("no microphone found")?;
        let supported = device
            .default_input_config()
            .map_err(|e| anyhow!("microphone: {e}"))?;
        let config = supported.config();
        let (rate, channels) = (config.sample_rate, config.channels as usize);
        let samples = Arc::new(Mutex::new(Vec::new()));
        let sink = samples.clone();
        let err = |e| eprintln!("localhand: microphone error: {e}");
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream::<f32, _, _>(
                config,
                move |data, _| push_mono(&sink, data.iter().copied(), channels),
                err,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream::<i16, _, _>(
                config,
                move |data, _| {
                    push_mono(
                        &sink,
                        data.iter().map(|s| *s as f32 / i16::MAX as f32),
                        channels,
                    )
                },
                err,
                None,
            ),
            other => return Err(anyhow!("unsupported microphone format {other:?}")),
        }
        .map_err(|e| anyhow!("could not open the microphone: {e}"))?;
        stream
            .play()
            .map_err(|e| anyhow!("could not start the microphone: {e}"))?;
        Ok(Recorder {
            stream: Some(stream),
            samples,
            rate,
        })
    }

    #[cfg(test)]
    fn for_test(samples: Vec<f32>, rate: u32) -> Recorder {
        Recorder {
            stream: None,
            samples: Arc::new(Mutex::new(samples)),
            rate,
        }
    }

    /// Loudness of the last `bars` slices of about 50 ms each, from 0 to 1,
    /// for drawing a live waveform.
    pub fn levels(&self, bars: usize) -> Vec<f32> {
        let s = self.samples.lock().unwrap();
        let slice = (self.rate as usize / 20).max(1);
        let start = s.len().saturating_sub(slice * bars);
        let mut out: Vec<f32> = s[start..]
            .chunks(slice)
            .map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32).sqrt())
            .map(|rms| (rms * 8.0).min(1.0))
            .collect();
        while out.len() < bars {
            out.insert(0, 0.0);
        }
        out
    }

    /// Stops recording and returns 16 kHz mono audio.
    pub fn stop(self) -> Vec<f32> {
        drop(self.stream);
        let raw = std::mem::take(&mut *self.samples.lock().unwrap());
        resample(&raw, self.rate, WHISPER_RATE)
    }
}

fn push_mono(sink: &Mutex<Vec<f32>>, data: impl Iterator<Item = f32>, channels: usize) {
    let all: Vec<f32> = data.collect();
    let mut out = sink.lock().unwrap();
    for frame in all.chunks(channels.max(1)) {
        out.push(frame.iter().sum::<f32>() / frame.len() as f32);
    }
}

/// Linear resampling; good enough for speech.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let n = (input.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let pos = i as f64 * ratio;
            let j = pos as usize;
            let frac = (pos - j as f64) as f32;
            let a = input[j];
            let b = *input.get(j + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}

/// Turns speech into text with a Whisper model, on this computer.
pub struct Transcriber {
    ctx: WhisperContext,
}

impl Transcriber {
    pub fn load(model: &Path) -> Result<Transcriber> {
        whisper_rs::install_logging_hooks(); // keep whisper.cpp's logs off the terminal
        let ctx = WhisperContext::new_with_params(model, WhisperContextParameters::default())
            .map_err(|e| anyhow!("could not load the speech model {}: {e}", model.display()))?;
        Ok(Transcriber { ctx })
    }

    /// `audio` must be 16 kHz mono.
    pub fn transcribe(&self, audio: &[f32]) -> Result<String> {
        if audio.len() < WHISPER_RATE as usize / 2 {
            return Ok(String::new()); // under half a second: nothing said
        }
        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| anyhow!("speech model: {e}"))?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("en"));
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_special(false);
        params.set_print_timestamps(false);
        params.set_no_context(true);
        params.set_suppress_blank(true);
        // Names Whisper would otherwise mishear ("Claude" as "the Lord").
        params.set_initial_prompt(VOCABULARY);
        state
            .full(params, audio)
            .map_err(|e| anyhow!("transcribing: {e}"))?;
        let text: Vec<String> = state
            .as_iter()
            .filter_map(|s| s.to_str_lossy().ok().map(|t| t.trim().to_string()))
            .collect();
        Ok(clean(&text.join(" ")))
    }
}

/// Drops Whisper's non-speech markers such as [BLANK_AUDIO], (silence) or
/// [Music], so silence or noise never becomes a task.
pub fn clean(text: &str) -> String {
    let mut out = String::new();
    let mut depth = 0;
    for c in text.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    let out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if out.chars().any(|c| c.is_alphanumeric()) {
        out
    } else {
        String::new()
    }
}

/// Speaks text aloud with the Mac's built-in voice. Kill the child to stop.
pub fn speak(text: &str) -> Option<Child> {
    Command::new("say").arg(text).spawn().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_pad_and_scale() {
        let r = Recorder::for_test(
            vec![0.0; 800].into_iter().chain(vec![0.5; 800]).collect(),
            16_000,
        );
        let l = r.levels(4);
        assert_eq!(l.len(), 4);
        assert_eq!(l[..2], [0.0, 0.0]);
        assert_eq!(l[3], 1.0); // loud speech is capped at 1
    }

    #[test]
    fn non_speech_markers_are_dropped() {
        assert_eq!(clean("[BLANK_AUDIO]"), "");
        assert_eq!(clean(" (silence) "), "");
        assert_eq!(clean("[Music] ..."), "");
        assert_eq!(
            clean("What is in my notes? [BLANK_AUDIO]"),
            "What is in my notes?"
        );
    }

    #[test]
    fn resample_halves_and_keeps_shape() {
        let input: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let out = resample(&input, 32_000, 16_000);
        assert_eq!(out.len(), 16);
        assert_eq!(out[1], 2.0);
    }

    /// Needs the model and macOS `say`; run with `cargo test --features desktop -- --ignored`.
    #[test]
    #[ignore]
    fn hears_what_say_says() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("x.wav");
        let ok = Command::new("say")
            .args([
                "-o",
                wav.to_str().unwrap(),
                "--data-format=LEF32@16000",
                "Read my notes and tell me what is urgent.",
            ])
            .status()
            .unwrap()
            .success();
        assert!(ok);
        let bytes = std::fs::read(&wav).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
        let audio: Vec<f32> = bytes[data..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let t = Transcriber::load(&default_model_path()).unwrap();
        let text = t.transcribe(&audio).unwrap().to_lowercase();
        assert!(
            text.contains("notes") && text.contains("urgent"),
            "heard {text:?}"
        );
    }
}
