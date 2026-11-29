use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.95,
            top_p: 0.92,
            repetition_penalty: 1.05,
            seed: 42,
        }
    }
}

pub struct Sampler {
    pub config: SamplerConfig,
    rng: SmallRng,
}

impl Sampler {
    pub fn new(config: SamplerConfig) -> Self {
        Self {
            rng: SmallRng::seed_from_u64(config.seed),
            config,
        }
    }

    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u16]) -> Option<u16> {
        if logits.is_empty() {
            return None;
        }

        if self.config.repetition_penalty > 1.0 {
            let p = self.config.repetition_penalty;
            let mut seen = [false; 512];
            for &tid in recent_tokens {
                let idx = tid as usize;
                if idx < seen.len() {
                    if seen[idx] {
                        continue;
                    }
                    seen[idx] = true;
                }
                if let Some(slot) = logits.get_mut(idx) {
                    if slot.is_finite() {
                        if *slot > 0.0 {
                            *slot /= p;
                        } else {
                            *slot *= p;
                        }
                    }
                }
            }
        }

        let mut candidates: Vec<(u16, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v.is_finite() { Some((i as u16, v)) } else { None })
            .collect();

        if candidates.is_empty() {
            return None;
        }

        if self.config.temperature <= 1e-4 {
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            return Some(candidates[0].0);
        }

        let inv_temp = 1.0 / self.config.temperature;
        let max_val = candidates
            .iter()
            .map(|&(_, v)| v * inv_temp)
            .fold(f32::NEG_INFINITY, f32::max);

        let mut probs: Vec<(u16, f32)> = candidates
            .into_iter()
            .map(|(id, v)| (id, ((v * inv_temp) - max_val).exp()))
            .collect();

        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return Some(probs[0].0);
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }

        probs.sort_by(|a, b| b.1.total_cmp(&a.1));

        let top_p = self.config.top_p.clamp(0.01, 1.0);
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = idx + 1;
                break;
            }
        }
        let nucleus = &probs[..cutoff];
        let nucleus_sum: f32 = nucleus.iter().map(|&(_, p)| p).sum();
        let r: f32 = self.rng.gen::<f32>() * nucleus_sum;
        let mut acc = 0.0f32;
        for &(id, p) in nucleus {
            acc += p;
            if acc >= r {
                return Some(id);
            }
        }
        Some(nucleus.last().map(|&(id, _)| id).unwrap_or(probs[0].0))
    }
}
