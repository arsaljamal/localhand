//! Activity journal: what the person works on, observed from the app in front
//! and its window title, sampled every few seconds and stored in two places.
//!
//! - **personal** (`~/.localhand/journal/personal`): only what is clearly
//!   personal (rules below). Feeds daily summaries and memory.
//! - **work** (`~/.localhand/journal/work`): everything else. Stays on this
//!   computer, is never used for training or summaries, and is deleted after
//!   30 days.
//!
//! When in doubt an observation goes to **work**: a wrong "work" costs a
//! little memory, a wrong "personal" could put employer data into training.
//! Secrets (keys, tokens, email addresses, long numbers) are removed before
//! anything is written. Nothing is ever sent anywhere.

use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

pub const KEEP_WORK_DAYS: i64 = 30;
/// A long stretch in one window is written out at least this often.
pub const CHECKPOINT_SECS: u64 = 300;
pub const KEEP_PERSONAL_RAW_DAYS: i64 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    Personal,
    Work,
}

/// One stretch of time in one app and window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub start: u64,
    pub end: u64,
    pub app: String,
    pub title: String,
}

/// Patterns that decide the store. Work is checked first; anything matching
/// neither goes to work. Editable in ~/.localhand/journal-rules.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rules {
    pub work: Vec<String>,
    pub personal: Vec<String>,
    /// Apps never recorded at all (password managers, the lock screen).
    pub ignore_apps: Vec<String>,
}

impl Default for Rules {
    fn default() -> Self {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect();
        Rules {
            work: s(&[
                "(?i)slack",
                "(?i)hungerstation",
                "(?i)delivery ?hero",
                "(?i)\\bhs[-_ ]",
                "(?i)jira",
                "(?i)confluence",
                "(?i)okta",
                "(?i)globalprotect",
                "(?i)datadog",
                "(?i)grafana",
                "(?i)pagerduty",
                "(?i)\\bmeet\\b",
                "(?i)zoom",
                "(?i)teams",
                "(?i)outlook",
                "(?i)sentinel",
                "(?i)pr-work",
            ]),
            personal: s(&[
                "(?i)localhand",
                "(?i)repovet",
                "(?i)\\bgrasp\\b",
                "(?i)\\baisle\\b",
                "(?i)drill-down",
                "(?i)job-search",
                "(?i)ai-job-search",
                "(?i)/personal/",
                "(?i)github\\.com/arsaljamal",
                "(?i)linkedin",
                "(?i)papers?/",
            ]),
            ignore_apps: s(&[
                "(?i)1password",
                "(?i)keychain",
                "(?i)loginwindow",
                "(?i)screensaver",
            ]),
        }
    }
}

impl Rules {
    pub fn load(path: &Path) -> Rules {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    fn any(patterns: &[String], text: &str) -> bool {
        patterns
            .iter()
            .any(|p| Regex::new(p).map(|r| r.is_match(text)).unwrap_or(false))
    }

    /// None means: do not record this at all.
    pub fn classify(&self, app: &str, title: &str) -> Option<Store> {
        if Self::any(&self.ignore_apps, app) {
            return None;
        }
        let both = format!("{app} {title}");
        if Self::any(&self.work, &both) {
            Some(Store::Work)
        } else if Self::any(&self.personal, &both) {
            Some(Store::Personal)
        } else {
            Some(Store::Work)
        }
    }
}

static SECRETS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
        r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}",
        r"\bgithub_pat_[A-Za-z0-9_]{20,}",
        r"\bsk-[A-Za-z0-9_\-]{20,}",
        r"\bxox[abprs]-[A-Za-z0-9\-]{10,}",
        r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
        r"\b\d{8,}\b",
    ]
    .iter()
    .map(|p| Regex::new(p).expect("valid secret pattern"))
    .collect()
});

/// Removes anything that looks like a key, token, email address or long number.
pub fn scrub(text: &str) -> String {
    let mut t = text.to_string();
    for re in SECRETS.iter() {
        t = re.replace_all(&t, "[removed]").to_string();
    }
    t.chars().take(200).collect()
}

/// Joins samples into entries: the same app and title in a row extend the
/// current entry; a change closes it.
#[derive(Default)]
pub struct Journal {
    current: Option<(Store, Entry)>,
}

impl Journal {
    /// Feeds one sample; returns a finished entry when the app or title changed.
    pub fn sample(
        &mut self,
        rules: &Rules,
        now: u64,
        app: &str,
        title: &str,
    ) -> Option<(Store, Entry)> {
        let title = scrub(title);
        let store = rules.classify(app, &title);
        if let Some((st, e)) = &mut self.current
            && e.app == app
            && e.title == title
        {
            // Long stretches are saved every 5 minutes, so nothing is lost on a crash.
            if now.saturating_sub(e.start) >= CHECKPOINT_SECS {
                let done = (
                    *st,
                    Entry {
                        end: now,
                        ..e.clone()
                    },
                );
                e.start = now;
                e.end = now;
                return Some(done);
            }
            e.end = now;
            return None;
        }
        let done = self.current.take();
        if let Some(store) = store {
            self.current = Some((
                store,
                Entry {
                    start: now,
                    end: now,
                    app: app.to_string(),
                    title,
                },
            ));
        }
        done
    }

    /// Closes the current entry (on pause or exit).
    pub fn flush(&mut self) -> Option<(Store, Entry)> {
        self.current.take()
    }
}

pub fn dir(root: &Path, store: Store) -> PathBuf {
    root.join(match store {
        Store::Personal => "personal",
        Store::Work => "work",
    })
}

/// Appends a finished entry to its store's file for the day it ended.
pub fn write(root: &Path, store: Store, e: &Entry) -> Result<()> {
    let d = dir(root, store);
    std::fs::create_dir_all(&d)?;
    let day = crate::recall::date((e.end / 86_400) as i64);
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(d.join(format!("{day}.jsonl")))?;
    writeln!(f, "{}", serde_json::to_string(e)?)?;
    Ok(())
}

/// Deletes work entries older than 30 days and raw personal entries older than 7.
pub fn prune(root: &Path, today: i64) {
    for (store, keep) in [
        (Store::Work, KEEP_WORK_DAYS),
        (Store::Personal, KEEP_PERSONAL_RAW_DAYS),
    ] {
        let oldest = crate::recall::date(today - keep);
        if let Ok(rd) = std::fs::read_dir(dir(root, store)) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.ends_with(".jsonl") && name[..name.len() - 6] < *oldest {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
}

/// Deletes everything recorded today, in both stores.
pub fn forget_day(root: &Path, day: &str) {
    for store in [Store::Personal, Store::Work] {
        let _ = std::fs::remove_file(dir(root, store).join(format!("{day}.jsonl")));
    }
}

/// Time per app and window for one day in one store, longest first, as lines
/// like "localhand (iTerm2): 1 h 20 min".
pub fn day_totals(root: &Path, store: Store, day: &str) -> Vec<String> {
    let text =
        std::fs::read_to_string(dir(root, store).join(format!("{day}.jsonl"))).unwrap_or_default();
    let mut totals: std::collections::HashMap<String, u64> = Default::default();
    for e in text
        .lines()
        .filter_map(|l| serde_json::from_str::<Entry>(l).ok())
    {
        let key = if e.title.is_empty() {
            e.app.clone()
        } else {
            format!("{} ({})", e.title, e.app)
        };
        *totals.entry(key).or_default() += e.end.saturating_sub(e.start).max(1);
    }
    let mut v: Vec<(String, u64)> = totals.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    v.into_iter()
        .map(|(k, s)| {
            let m = s / 60;
            let when = if m >= 60 {
                format!("{} h {} min", m / 60, m % 60)
            } else {
                format!("{} min", m.max(1))
            };
            format!("{k}: {when}")
        })
        .collect()
}

/// Root folder: ~/.localhand/journal
pub fn default_root() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".localhand").join("journal")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsure_goes_to_work() {
        let r = Rules::default();
        assert_eq!(r.classify("Slack", "general - Slack"), Some(Store::Work));
        assert_eq!(
            r.classify("Google Chrome", "Meet - planning"),
            Some(Store::Work)
        );
        assert_eq!(
            r.classify("iTerm2", "~/personal/localhand — cargo test"),
            Some(Store::Personal)
        );
        assert_eq!(
            r.classify("Google Chrome", "arsaljamal/repovet · GitHub"),
            Some(Store::Personal)
        );
        assert_eq!(
            r.classify("Google Chrome", "Some news site"),
            Some(Store::Work),
            "unknown means work"
        );
        assert_eq!(
            r.classify("iTerm2", "localhand on HungerStation laptop"),
            Some(Store::Work),
            "work wins over personal"
        );
        assert_eq!(
            r.classify("1Password", "vault"),
            None,
            "password managers are never recorded"
        );
    }

    #[test]
    fn secrets_are_scrubbed() {
        let t = scrub(&format!(
            "token {} for arsal@example.com id 123456789012",
            ["ghp", "_", &"a".repeat(36)].concat()
        ));
        assert!(
            !t.contains("ghp_") && !t.contains("@example.com") && !t.contains("123456789012"),
            "{t}"
        );
    }

    #[test]
    fn samples_join_into_entries() {
        let r = Rules::default();
        let mut j = Journal::default();
        assert_eq!(j.sample(&r, 100, "iTerm2", "~/personal/localhand"), None);
        assert_eq!(j.sample(&r, 115, "iTerm2", "~/personal/localhand"), None);
        let (store, e) = j.sample(&r, 130, "Slack", "general").unwrap();
        assert_eq!((store, e.start, e.end), (Store::Personal, 100, 115));
        let (store, _) = j.flush().unwrap();
        assert_eq!(store, Store::Work);
    }

    #[test]
    fn long_stretches_are_checkpointed() {
        let r = Rules::default();
        let mut j = Journal::default();
        assert_eq!(j.sample(&r, 0, "iTerm2", "~/personal/localhand"), None);
        assert_eq!(j.sample(&r, 200, "iTerm2", "~/personal/localhand"), None);
        let (_, e) = j
            .sample(&r, 300, "iTerm2", "~/personal/localhand")
            .expect("saved at 5 minutes");
        assert_eq!((e.start, e.end), (0, 300));
        let (_, e) = j.flush().unwrap();
        assert_eq!(
            e.start, 300,
            "the next stretch starts where the saved one ended"
        );
    }

    #[test]
    fn stores_totals_prune_and_forget() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let day0 = 20_803 * 86_400;
        let e = |s: u64, d: u64, t: &str| Entry {
            start: day0 + s,
            end: day0 + s + d,
            app: "iTerm2".into(),
            title: t.into(),
        };
        write(root, Store::Personal, &e(0, 3_600, "localhand")).unwrap();
        write(root, Store::Personal, &e(4_000, 1_200, "localhand")).unwrap();
        write(root, Store::Personal, &e(6_000, 600, "repovet")).unwrap();
        let totals = day_totals(root, Store::Personal, "2026-12-16");
        assert_eq!(
            totals,
            ["localhand (iTerm2): 1 h 20 min", "repovet (iTerm2): 10 min"]
        );

        let old = Entry {
            start: 0,
            end: (20_803 - 40) * 86_400,
            app: "Slack".into(),
            title: "x".into(),
        };
        write(root, Store::Work, &old).unwrap();
        prune(root, 20_803);
        assert_eq!(
            std::fs::read_dir(super::dir(root, Store::Work))
                .unwrap()
                .count(),
            0,
            "old work entries deleted"
        );

        forget_day(root, "2026-12-16");
        assert!(day_totals(root, Store::Personal, "2026-12-16").is_empty());
    }
}
