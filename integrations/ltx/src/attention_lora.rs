//! Multi-block self-attention LoRA. Override only selected linear weights in each
//! freshly constructed block; the streaming cache keeps original frozen tensors.
use candle_core::{DType, Device, Result, Shape, Tensor, Var};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use candle_video::utils::deterministic_rng::Pcg32;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};
fn default_blocks() -> Vec<usize> {
    vec![27]
}
fn is_legacy_blocks(blocks: &[usize]) -> bool {
    blocks == [27]
}
const WIDTH: usize = 2048;
#[cfg(any(windows, test))]
pub fn memory_available(ram: usize, vram: usize) -> bool {
    ram >= 4 * (1usize << 30) && vram >= 8 * (1usize << 30)
}
pub const CONFIG_KEY: &str = "aster.attention.v2.config_json";
fn prefix(block: usize) -> String {
    format!("transformer_blocks.{block}.attn1")
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_blocks", skip_serializing_if = "is_legacy_blocks")]
    pub blocks: Vec<usize>,
    pub rank: usize,
    pub alpha: f64,
    pub learning_rate: f64,
    pub targets: Vec<String>,
    pub batch_size: usize,
    pub gradient_accumulation: usize,
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        let allowed = ["to_q", "to_k", "to_v", "to_out.0"];
        if self.blocks.is_empty()
            || self.blocks.iter().any(|b| *b >= 28)
            || self.blocks.windows(2).any(|pair| pair[0] >= pair[1])
        {
            candle_core::bail!("select unique, increasing block indices in 0..28")
        }
        if !(1..=64).contains(&self.rank)
            || !self.alpha.is_finite()
            || !(0. < self.alpha && self.alpha <= 128.)
            || !(0. < self.learning_rate && self.learning_rate <= 1.)
            || !(1..=2).contains(&self.batch_size)
            || !(1..=32).contains(&self.gradient_accumulation)
            || self.targets.is_empty()
            || self.targets.iter().any(|s| !allowed.contains(&s.as_str()))
            || self.targets.iter().collect::<HashSet<_>>().len() != self.targets.len()
        {
            candle_core::bail!(
                "invalid attention options: rank 1..64, alpha (0,128], lr (0,1], batch 1..2, accumulation 1..32 and unique supported targets required"
            )
        }
        Ok(())
    }
}
#[derive(Clone)]
pub struct Adapter {
    pub config: Config,
    matrices: Vec<(Tensor, Tensor)>,
    pub scale: f64,
}
fn adjusted(weight: &Tensor, a: &Tensor, b: &Tensor, factor: f64) -> Result<Tensor> {
    (weight.to_dtype(DType::F32)? + b.matmul(a)?.affine(factor, 0.)?)?.to_dtype(weight.dtype())
}
impl Adapter {
    pub fn init(config: Config, dev: &Device) -> Result<Self> {
        config.validate()?;
        let mut rng = Pcg32::new(73, 1442695040888963407);
        let matrices = (0..config.blocks.len() * config.targets.len())
            .map(|_| {
                Ok((
                    rng.randn((config.rank, WIDTH), dev)?
                        .affine(1. / (WIDTH as f64).sqrt(), 0.)?,
                    Tensor::zeros((WIDTH, config.rank), DType::F32, dev)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config,
            matrices,
            scale: 1.,
        })
    }
    pub fn trainable(&mut self) -> Result<Vec<Var>> {
        let mut vars = Vec::new();
        for (a, b) in &mut self.matrices {
            for t in [a, b] {
                let v = Var::from_tensor(t)?;
                *t = v.as_tensor().clone();
                vars.push(v);
            }
        }
        Ok(vars)
    }
    pub fn overlay(&self, block: usize, base: VarBuilder<'static>) -> Result<VarBuilder<'static>> {
        let Ok(position) = self.config.blocks.binary_search(&block) else {
            return Ok(base);
        };
        if self.scale == 0. {
            return Ok(base);
        }
        let target_count = self.config.targets.len();
        let start = position * target_count;
        let mut replacements = HashMap::new();
        for (name, (a, b)) in self
            .config
            .targets
            .iter()
            .zip(&self.matrices[start..start + target_count])
        {
            let key = format!("attn1.{name}.weight");
            let weight = base.get((WIDTH, WIDTH), &key)?;
            replacements.insert(
                key,
                adjusted(
                    &weight,
                    a,
                    b,
                    self.scale * self.config.alpha / self.config.rank as f64,
                )?,
            );
        }
        let device = base.device().clone();
        Ok(VarBuilder::from_backend(
            Box::new(Overlay { base, replacements }),
            DType::BF16,
            device,
        ))
    }
    fn marker() -> String {
        format!("aster.attention.v2.{}.sgd_step", crate::lora::BASE)
    }
    fn tensors(&self, step: u32) -> crate::weights::Result<HashMap<String, Tensor>> {
        let mut map = HashMap::from([
            (Self::marker(), Tensor::new(step, &Device::Cpu)?),
            (
                CONFIG_KEY.into(),
                Tensor::new(serde_json::to_vec(&self.config)?.as_slice(), &Device::Cpu)?,
            ),
        ]);
        for (block, chunk) in self
            .config
            .blocks
            .iter()
            .zip(self.matrices.chunks_exact(self.config.targets.len()))
        {
            let prefix = prefix(*block);
            for (name, (a, b)) in self.config.targets.iter().zip(chunk) {
                map.insert(format!("{prefix}.{name}.lora_A.weight"), a.detach());
                map.insert(format!("{prefix}.{name}.lora_B.weight"), b.detach());
            }
        }
        Ok(map)
    }
    pub fn save(&self, path: &Path, step: u32) -> crate::weights::Result<()> {
        crate::lora::save_checkpoint(self.tensors(step)?, path)
    }
    pub fn load(mut map: HashMap<String, Tensor>, dev: &Device, scale: f64) -> Result<(Self, u32)> {
        let mut get = |k: &str| {
            map.remove(k)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing key {k}")))
        };
        let step = get(&Self::marker())?.to_scalar::<u32>()?;
        let config: Config = serde_json::from_slice(&get(CONFIG_KEY)?.to_vec1::<u8>()?)
            .map_err(candle_core::Error::wrap)?;
        config.validate()?;
        let mut matrices = Vec::new();
        for block in &config.blocks {
            let prefix = prefix(*block);
            for name in &config.targets {
                let mut take = |part: &str, dims: [usize; 2]| -> Result<Tensor> {
                    let t = get(&format!("{prefix}.{name}.lora_{part}.weight"))?;
                    if t.dtype() != DType::F32
                        || t.dims() != dims
                        || !t
                            .flatten_all()?
                            .to_vec1::<f32>()?
                            .iter()
                            .all(|x| x.is_finite())
                    {
                        candle_core::bail!("invalid attention LoRA tensor")
                    }
                    t.to_device(dev)
                };
                matrices.push((
                    take("A", [config.rank, WIDTH])?,
                    take("B", [WIDTH, config.rank])?,
                ));
            }
        }
        if !map.is_empty() {
            candle_core::bail!("unexpected attention LoRA keys")
        }
        Ok((
            Self {
                config,
                matrices,
                scale,
            },
            step,
        ))
    }
}
struct Overlay {
    base: VarBuilder<'static>,
    replacements: HashMap<String, Tensor>,
}
impl SimpleBackend for Overlay {
    fn get(&self, s: Shape, name: &str, h: Init, dtype: DType, _: &Device) -> Result<Tensor> {
        if let Some(t) = self.replacements.get(name) {
            if t.shape() != &s {
                candle_core::bail!("adapter shape mismatch")
            }
            t.to_dtype(dtype)
        } else {
            self.base.get_with_hints_dtype(s, name, h, dtype)
        }
    }
    fn get_unchecked(&self, name: &str, dtype: DType, _: &Device) -> Result<Tensor> {
        if let Some(t) = self.replacements.get(name) {
            t.to_dtype(dtype)
        } else {
            self.base.get_unchecked_dtype(name, dtype)
        }
    }
    fn contains_tensor(&self, name: &str) -> bool {
        self.base.contains_tensor(name)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn toy(which: usize, a: &Tensor, b: &Tensor, w: &Tensor) -> Result<Tensor> {
        let x = Tensor::new(&[[0.8f32, -0.3], [0.2, 0.7]], w.device())?;
        let adapted = adjusted(w, a, b, 0.7)?;
        let project =
            |input: &Tensor, i| input.matmul(&(if which == i { &adapted } else { w }).t()?);
        let q = project(&x, 0)?;
        let k = project(&x, 1)?;
        let v = project(&x, 2)?;
        let p = candle_nn::ops::softmax(&q.matmul(&k.t()?)?.affine(1. / 2f64.sqrt(), 0.)?, 1)?;
        project(&p.matmul(&v)?, 3)?.sqr()?.sum_all()
    }

    #[test]
    fn four_attention_gradients_match_central_differences() -> Result<()> {
        check_gradients(&Device::Cpu)
    }
    #[test]
    #[ignore = "requires CUDA device"]
    fn cuda_attention_gradients() -> Result<()> {
        check_gradients(&Device::new_cuda(0)?)
    }
    fn check_gradients(d: &Device) -> Result<()> {
        use candle_nn::Optimizer;
        let w = Tensor::new(&[[0.9f32, 0.4], [-0.2, 0.65]], d)?;
        let frozen = w.to_vec2::<f32>()?;
        for which in 0..4 {
            let a = Var::from_tensor(&Tensor::new(&[[0.4f32, 0.8]], d)?)?;
            let b = Var::from_tensor(&Tensor::new(&[[0.5f32], [-0.6]], d)?)?;
            let g = toy(which, &a, &b, &w)?.backward()?;
            for (is_a, var) in [(true, &a), (false, &b)] {
                let values = var.flatten_all()?.to_vec1::<f32>()?;
                let actual = g.get(var).unwrap().flatten_all()?.to_vec1::<f32>()?;
                for i in 0..values.len() {
                    let eval = |delta: f32| -> Result<f32> {
                        let mut v = values.clone();
                        v[i] += delta;
                        let t = Tensor::from_vec(v, var.shape(), d)?;
                        toy(
                            which,
                            if is_a { &t } else { &a },
                            if is_a { &b } else { &t },
                            &w,
                        )?
                        .to_scalar::<f32>()
                    };
                    let numeric = (eval(0.002)? - eval(-0.002)?) / 0.004;
                    assert!(
                        (actual[i] - numeric).abs() < 0.00015,
                        "target {which}: {} vs {numeric}",
                        actual[i]
                    );
                }
            }
            assert!(!w.is_variable());
            let old = b.to_vec2::<f32>()?;
            candle_nn::SGD::from_slice(&[&a, &b], 0.1)?.step(&g)?;
            assert_ne!(old, b.to_vec2::<f32>()?);
            assert_eq!(frozen, w.to_vec2::<f32>()?);
        }
        Ok(())
    }
    #[test]
    fn selecting_only_k_scales_its_update_and_preserves_cached_weights() -> Result<()> {
        let d = &Device::Cpu;
        let shape = (WIDTH, WIDTH);
        let names = ["to_q", "to_k", "to_v", "to_out.0"];
        let mut weights = HashMap::new();
        for (index, name) in names.iter().enumerate() {
            let w = Tensor::new((index + 1) as f32, d)?
                .to_dtype(DType::BF16)?
                .broadcast_as(shape)?;
            weights.insert(format!("attn1.{name}.weight"), w);
        }
        let base = VarBuilder::from_tensors(weights, DType::BF16, d);
        let config = Config {
            blocks: default_blocks(),
            rank: 2,
            alpha: 4.,
            learning_rate: 0.01,
            targets: vec!["to_k".into()],
            batch_size: 1,
            gradient_accumulation: 1,
        };
        let adapter = Adapter {
            config,
            scale: 0.5,
            matrices: vec![(
                Tensor::ones((2, WIDTH), DType::F32, d)?,
                Tensor::full(2f32, (WIDTH, 2), d)?,
            )],
        };
        let overlay = adapter.overlay(27, base.clone())?;
        for (index, name) in names.iter().enumerate() {
            let key = format!("attn1.{name}.weight");
            let original = base.get(shape, &key)?;
            let effective = overlay.get(shape, &key)?;
            let base_value = (index + 1) as f32;
            if *name != "to_k" {
                assert_eq!(original.id(), effective.id());
            }
            let expected = if *name == "to_k" {
                base_value + 4.
            } else {
                base_value
            };
            assert_eq!(
                effective
                    .get(0)?
                    .get(0)?
                    .to_dtype(DType::F32)?
                    .to_scalar::<f32>()?,
                expected
            );
            assert_eq!(
                original
                    .get(0)?
                    .get(0)?
                    .to_dtype(DType::F32)?
                    .to_scalar::<f32>()?,
                base_value
            );
        }
        Ok(())
    }
    #[test]
    fn gradient_crosses_a_frozen_block_between_two_adapters() -> Result<()> {
        let d = &Device::Cpu;
        let w = Tensor::new(&[[0.9f32, -0.2], [0.4, 0.7]], d)?;
        let input = Tensor::new(&[[1f32, -0.25], [0.4, 0.85]], d)?;
        let weights = [0.3f32, 0.7, -0.5, 0.4]
            .map(|v| Var::from_tensor(&Tensor::full(v, (1, 1), d).unwrap()).unwrap());
        let evaluate = |v: &[Tensor]| -> Result<Tensor> {
            let mut x = input.clone();
            for index in 0..3 {
                let key = match index {
                    0 | 2 => adjusted(
                        &w,
                        &v[index].broadcast_as((1, 2))?.contiguous()?,
                        &v[index + 1].broadcast_as((2, 1))?.contiguous()?,
                        0.5,
                    )?,
                    _ => w.clone(),
                };
                let k = x.matmul(&key.t()?)?;
                let probs = candle_nn::ops::softmax(&x.matmul(&k.t()?)?, 1)?;
                x = (&x + probs.matmul(&x)?.affine(0.3, 0.)?)?;
            }
            x.sqr()?.mean_all()
        };
        let vars = weights
            .iter()
            .map(|v| v.as_tensor().clone())
            .collect::<Vec<_>>();
        let g = evaluate(&vars)?.backward()?;
        for i in 0..vars.len() {
            let actual = g.get(&vars[i]).unwrap().sum_all()?.to_scalar::<f32>()?;
            let loss = |eps| -> Result<f32> {
                let mut vals = vars.clone();
                vals[i] = vals[i].affine(1., eps)?;
                evaluate(&vals)?.to_scalar::<f32>()
            };
            let numeric = (loss(0.005)? - loss(-0.005)?) / 0.01;
            assert!(
                actual.abs() > 1e-5 && (actual - numeric).abs() < 1e-4,
                "{actual} vs {numeric}"
            );
        }
        Ok(())
    }
    #[test]
    fn checkpoint_and_admission_bounds() -> crate::weights::Result<()> {
        let cfg = Config {
            blocks: vec![24, 27],
            rank: 2,
            alpha: 3.,
            learning_rate: 0.1,
            targets: vec!["to_q".into(), "to_out.0".into()],
            batch_size: 2,
            gradient_accumulation: 3,
        };
        let d = &Device::Cpu;
        let adapter = Adapter::init(cfg.clone(), d)?;
        let dir = Path::new("target/attention-tests");
        std::fs::create_dir_all(dir)?;
        let p = dir.join(format!("checkpoint-{}.safetensors", std::process::id()));
        adapter.save(&p, 5)?;
        let map = crate::lora::read_map(&p)?;
        std::fs::remove_file(p)?;
        let (copy, step) = Adapter::load(map.clone(), d, 0.5)?;
        assert_eq!(step, 5);
        assert_eq!(copy.config, cfg);
        for ((a, b), (c, e)) in adapter.matrices.iter().zip(&copy.matrices) {
            assert_eq!(a.to_vec2::<f32>()?, c.to_vec2::<f32>()?);
            assert_eq!(b.to_vec2::<f32>()?, e.to_vec2::<f32>()?);
        }
        for bad in [vec![], vec![24, 24], vec![27, 24], vec![28]] {
            let mut invalid = cfg.clone();
            invalid.blocks = bad;
            assert!(invalid.validate().is_err());
        }
        let mut missing = map.clone();
        missing.remove("transformer_blocks.24.attn1.to_q.lora_A.weight");
        assert!(Adapter::load(missing, d, 1.).is_err());
        assert_eq!(
            adapter.matrices[0].0.to_vec2::<f32>()?,
            copy.matrices[0].0.to_vec2::<f32>()?
        );
        let mut foreign = map.clone();
        foreign.remove(&Adapter::marker());
        assert!(Adapter::load(foreign, d, 1.).is_err());
        let mut bad = map;
        bad.insert(
            format!("{}.to_q.lora_A.weight", prefix(27)),
            Tensor::full(f32::INFINITY, (2, WIDTH), d)?,
        );
        assert!(Adapter::load(bad, d, 1.).is_err());
        assert!(!memory_available(1 << 30, 12usize << 30));
        assert!(!memory_available(64usize << 30, 3usize << 30));
        assert!(memory_available(4usize << 30, 8usize << 30));
        Ok(())
    }
}
