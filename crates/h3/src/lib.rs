//! Opt-in MiniMax H3 packed blocks and resident stack.

#[cfg(test)]
mod attention_probe;
#[cfg(test)]
mod block;
pub mod bundle;
pub mod case;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod ends;
pub mod fixture;
pub mod latent_rows;
pub mod layout;
pub mod metrics;
#[cfg(test)]
mod modulation;
pub mod sampler;
pub mod stack;
pub mod time_embedding;
