//! Opt-in MiniMax H3 single-block primitives.

#[cfg(test)]
mod attention_probe;
#[cfg(test)]
mod block;
pub mod bundle;
pub mod case;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod fixture;
pub mod metrics;
#[cfg(test)]
mod modulation;
