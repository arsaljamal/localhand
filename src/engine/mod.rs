//! Our own LLM engine, built one part at a time and proved against a
//! reference before it is used (see docs/engine-plan.md).

pub mod gguf;
pub mod tokenizer;
pub mod weights;
