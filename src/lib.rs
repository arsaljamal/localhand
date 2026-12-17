//! localhand: a helping hand that runs on your own computer, with a local
//! model. It reads freely, asks before it changes anything, and logs every step.

pub mod agent;
pub mod engine;
pub mod journal;
pub mod log;
pub mod memory;
pub mod model;
pub mod recall;
pub mod tools;
#[cfg(feature = "desktop")]
pub mod voice;
pub mod words;
