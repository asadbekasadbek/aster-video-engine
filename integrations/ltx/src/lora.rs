//! Aster v1 targets the final velocity projection of the verified 2B checkpoint.
use candle_core::{DType, Device, Result, Tensor, safetensors};
use std::{collections::HashMap, fs, io::Read, path::Path, sync::OnceLock};

pub const BASE: &str = "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f";
const A: &str = "transformer.proj_out.lora_A.weight";
const B: &str = "transformer.proj_out.lora_B.weight";
fn marker() -> String {
    format!("aster.lora.v1.base_sha256.{BASE}.sgd_step")
}
static REQUEST: OnceLock<(String, f64)> = OnceLock::new();

pub fn configure(
    path: Option<&str>,
    scale: Option<f64>,
    profile: &str,
) -> crate::weights::Result<()> {
    if let Some(path) = path {
        let scale = scale.unwrap_or(1.);
        if !scale.is_finite() || scale.abs() > 16. {
            return Err("LoRA scale must be finite and within [-16,16]".into());
        }
        if profile.contains("13b") || !crate::weights::streaming()? {
            return Err("LoRA v1 requires verified 2B Distilled in stream mode".into());
        }
        REQUEST
            .set((path.to_owned(), scale))
            .map_err(|_| "adapter already configured")?;
    } else if scale.is_some() {
        return Err("--lora-scale requires --lora".into());
    }
    Ok(())
}
pub fn configured(
    device: &Device,
    input: usize,
    output: usize,
) -> Result<(Option<Head>, Option<crate::attention_lora::Adapter>)> {
    let Some((path, scale)) = REQUEST.get() else {
        return Ok((None, None));
    };
    let map = read_map(Path::new(path))?;
    if map.contains_key(crate::attention_lora::CONFIG_KEY) {
        let (adapter, _) = crate::attention_lora::Adapter::load(map, device, *scale)?;
        Ok((None, Some(adapter)))
    } else {
        Ok((
            Some(Head::from_map(map, device, input, output, *scale)?.0),
            None,
        ))
    }
}
pub fn read_map(path: &Path) -> Result<HashMap<String, Tensor>> {
    let mut data = Vec::new();
    let limit = 17 * 1024 * 1024;
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        candle_core::bail!("oversized LoRA file")
    }
    safetensors::load_buffer(&data, &Device::Cpu)
}
pub fn request() -> Option<&'static (String, f64)> {
    REQUEST.get()
}
pub struct Head {
    pub a: Tensor,
    pub b: Tensor,
    pub scale: f64,
}
impl Head {
    pub fn apply(&self, x: &Tensor, base: &Tensor) -> Result<Tensor> {
        if self.scale == 0. {
            return Ok(base.clone());
        }
        let flat = x.detach().flatten_to(1)?.to_dtype(DType::F32)?;
        let delta = flat
            .matmul(&self.a.t()?)?
            .matmul(&self.b.t()?)?
            .reshape(base.shape())?;
        (base.to_dtype(DType::F32)? + delta.affine(self.scale, 0.)?)?.to_dtype(base.dtype())
    }
    pub fn load(
        path: &Path,
        dev: &Device,
        input: usize,
        output: usize,
        scale: f64,
    ) -> Result<(Self, u32)> {
        let mut data = Vec::new();
        let limit = 2 * 1024 * 1024;
        fs::File::open(path)?
            .take(limit + 1)
            .read_to_end(&mut data)?;
        if data.len() as u64 > limit {
            candle_core::bail!("oversized LoRA file")
        }
        let map = safetensors::load_buffer(&data, &Device::Cpu)?;
        Self::from_map(map, dev, input, output, scale)
    }
    fn from_map(
        mut map: HashMap<String, Tensor>,
        dev: &Device,
        input: usize,
        output: usize,
        scale: f64,
    ) -> Result<(Self, u32)> {
        let mut get = |key: &str| {
            map.remove(key)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing adapter key {key}")))
        };
        let step = get(&marker())?.to_scalar::<u32>()?;
        let a = get(A)?;
        let b = get(B)?;
        let (rank, width) = a.dims2()?;
        if !map.is_empty()
            || !(1..=64).contains(&rank)
            || width != input
            || b.dims() != [output, rank]
            || a.dtype() != DType::F32
            || b.dtype() != DType::F32
        {
            candle_core::bail!("incompatible proj_out adapter layout")
        }
        for t in [&a, &b] {
            if !t
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| v.is_finite())
            {
                candle_core::bail!("nonfinite adapter")
            }
        }
        Ok((
            Self {
                a: a.to_device(dev)?,
                b: b.to_device(dev)?,
                scale,
            },
            step,
        ))
    }
    pub fn save(&self, path: &Path, step: u32) -> crate::weights::Result<()> {
        let tensors = HashMap::from([
            (A.to_owned(), self.a.detach()),
            (B.to_owned(), self.b.detach()),
            (marker(), Tensor::new(step, &Device::Cpu)?),
        ]);
        save_checkpoint(tensors, path)
    }
}
pub(crate) fn save_checkpoint(
    tensors: HashMap<String, Tensor>,
    path: &Path,
) -> crate::weights::Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let result = (|| -> crate::weights::Result<()> {
        safetensors::save(&tensors, &tmp)?;
        fs::hard_link(&tmp, path)?;
        Ok(())
    })();
    fs::remove_file(tmp)?;
    result
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_wrong_base_dimensions_and_nonfinite_values() -> Result<()> {
        let dev = &Device::Cpu;
        let map = HashMap::from([
            (marker(), Tensor::new(9u32, dev)?),
            (A.to_owned(), Tensor::ones((2, 3), DType::F32, dev)?),
            (B.to_owned(), Tensor::ones((4, 2), DType::F32, dev)?),
        ]);
        assert_eq!(Head::from_map(map.clone(), dev, 3, 4, 1.)?.1, 9);
        assert!(Head::from_map(map.clone(), dev, 4, 4, 1.).is_err());
        let mut foreign = map.clone();
        foreign.remove(&marker());
        assert!(Head::from_map(foreign, dev, 3, 4, 1.).is_err());
        let mut bad = map;
        bad.insert(B.to_owned(), Tensor::full(f32::NAN, (4, 2), dev)?);
        assert!(Head::from_map(bad, dev, 3, 4, 1.).is_err());
        Ok(())
    }
    #[test]
    fn scale_controls_low_rank_update() -> Result<()> {
        let device = &Device::Cpu;
        let mut h = Head {
            a: Tensor::new(&[[2f32, 1.]], device)?,
            b: Tensor::new(&[[3f32]], device)?,
            scale: 0.5,
        };
        let x = Tensor::new(&[[[1f32, 2.]]], device)?;
        let base = Tensor::new(&[[[7f32]]], device)?;
        assert_eq!(h.apply(&x, &base)?.flatten_all()?.to_vec1::<f32>()?, [13.]);
        h.scale = 0.;
        assert_eq!(h.apply(&x, &base)?.flatten_all()?.to_vec1::<f32>()?, [7.]);
        Ok(())
    }
}
