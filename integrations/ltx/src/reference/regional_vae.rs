//! Scoped latent revision for the streamed 2B VAE. The DiT generates both
//! candidates in full. Each raw VAE tile depends on its prepared input only.
use super::{
    revision_cache::{Cache, Entry},
    revision_review::Mask,
};
use crate::{
    inference, vae_half,
    weights::{self, Result},
};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_video::{models::ltx_video::configs::presets, utils::deterministic_rng::Pcg32};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const BUDGET_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Full,
    Selective,
    Verify,
}

#[derive(Clone, Copy, Debug)]
struct Region {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

impl Region {
    fn parse(value: &str, [height, width]: [usize; 2]) -> Result<Self> {
        let values = value
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<usize>, _>>()?;
        let [left, top, w, h] = values.as_slice() else {
            return Err("revision region must be x,y,width,height in latent cells".into());
        };
        let right = left.checked_add(*w).filter(|&n| n <= width && *w > 0);
        let bottom = top.checked_add(*h).filter(|&n| n <= height && *h > 0);
        match (right, bottom) {
            (Some(right), Some(bottom)) => Ok(Self {
                left: *left,
                top: *top,
                right,
                bottom,
            }),
            _ => Err("revision region exceeds the latent grid".into()),
        }
    }

    fn replace(self, base: &Tensor, candidate: &Tensor) -> candle_core::Result<Tensor> {
        if base.shape() != candidate.shape() || base.dtype() != candidate.dtype() {
            candle_core::bail!("latent revision candidates must share a shape and precision");
        }
        base.slice_assign(
            &[
                0..base.dim(0)?,
                0..base.dim(1)?,
                0..base.dim(2)?,
                self.top..self.bottom,
                self.left..self.right,
            ],
            &candidate.i((.., .., .., self.top..self.bottom, self.left..self.right))?,
        )
    }
}

#[derive(Debug)]
pub(crate) struct Revision {
    mode: Mode,
    region: Region,
    pub prompt: String,
    pub mask: Option<Mask>,
    pub cache_dir: Option<PathBuf>,
    evidence: Option<PathBuf>,
}

pub(crate) struct Persistence<'a> {
    pub cache: &'a Cache,
    pub reference: Tensor,
    pub entry: Option<Entry>,
}

pub(crate) enum Scope {
    Standard,
    Global,
    Local(Revision),
}

impl Scope {
    pub(crate) fn from_env(eligible: bool, dimensions: [usize; 2]) -> Result<Self> {
        let mode = match std::env::var("ASTER_EXPERIMENT_VAE_REVISION").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("off") => return Ok(Self::Standard),
            Ok("global") => return Ok(Self::Global),
            Ok("full") => Mode::Full,
            Ok("selective") => Mode::Selective,
            Ok("verify") => Mode::Verify,
            _ => {
                return Err(
                    "ASTER_EXPERIMENT_VAE_REVISION must be off|global|full|selective|verify".into(),
                );
            }
        };
        if !eligible {
            return Err("VAE revision requires streamed 2B fullvae image-to-video".into());
        }
        let region = Region::parse(
            &std::env::var("ASTER_EXPERIMENT_VAE_REVISION_REGION")?,
            dimensions.map(|dim| dim / 32),
        )?;
        let prompt = std::env::var("ASTER_EXPERIMENT_VAE_REVISION_PROMPT")?;
        aster_core::planner::validate_prompt(&prompt)?;
        let [height, width] = dimensions;
        let mask = match std::env::var("ASTER_EXPERIMENT_VAE_REVISION_MASK") {
            Ok(text) => Some(Mask::parse(&text, [width, height])?),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.into()),
        };
        let evidence = std::env::var_os("ASTER_EXPERIMENT_VAE_REVISION_RGB_DIR").map(PathBuf::from);
        let cache_dir =
            std::env::var_os("ASTER_EXPERIMENT_VAE_REVISION_CACHE_DIR").map(PathBuf::from);
        if cache_dir.is_some() && matches!(mode, Mode::Full) {
            return Err("revision cache requires selective or verify mode".into());
        }
        if evidence.is_some() && !matches!(mode, Mode::Verify) {
            return Err("raw revision evidence requires verify mode".into());
        }
        Ok(Self::Local(Revision {
            mode,
            region,
            prompt,
            mask,
            evidence,
            cache_dir,
        }))
    }
}

impl Revision {
    pub(crate) fn decode(
        &self,
        model: &Path,
        [base, candidate]: [Tensor; 2],
        device: &Device,
        rng: &mut Pcg32,
        stream_tiles: bool,
        mut persistence: Option<Persistence<'_>>,
    ) -> Result<(Option<Tensor>, Tensor)> {
        let config = presets::v0_9_8_distilled_2b().vae;
        let small_tiles = inference::quality_small_tiles(base.dim(2)?);
        let sample_tile = if small_tiles { 256 } else { 512 };
        if base.dim(3)? * 32 <= sample_tile && base.dim(4)? * 32 <= sample_tile {
            return Err("VAE revision needs a profile larger than one spatial tile".into());
        }
        let vae = vae_half::Half::decoder(
            &config,
            weights::vae_half(model, false, device)?,
            small_tiles,
        )?;
        let updated = self.region.replace(&base, &candidate)?;
        drop(candidate);
        let stored = persistence.as_mut().and_then(|state| state.entry.take());
        let noise = match &stored {
            Some(entry) => entry.noise.to_device(device)?,
            None => rng.randn(base.shape(), device)?,
        };
        let prepare = |input: &Tensor| -> Result<Tensor> {
            Ok(inference::prepare_vae_input(
                &input.to_device(device)?,
                &noise,
                &vae.mean,
                &vae.std,
                config.scaling_factor as f32,
                true,
            )?)
        };
        let timestep = Tensor::full(0.05_f32, (1,), device)?.to_dtype(DType::BF16)?;
        let updated = prepare(&updated)?;
        device.synchronize()?;
        if matches!(self.mode, Mode::Full) {
            let prior = if self.mask.is_some() {
                let base = prepare(&base)?;
                device.synchronize()?;
                let start = Instant::now();
                let prior = vae.decode(&base, &timestep, false, stream_tiles)?;
                device.synchronize()?;
                println!(
                    "vae_revision=base_full decode_ms={}",
                    start.elapsed().as_millis()
                );
                Some(prior.contiguous()?.to_device(&Device::Cpu)?)
            } else {
                None
            };
            let start = Instant::now();
            let video = vae.decode(&updated, &timestep, false, stream_tiles)?;
            device.synchronize()?;
            println!(
                "vae_revision=full decode_ms={}",
                start.elapsed().as_millis()
            );
            return Ok((prior, video));
        }
        let prepared_base = prepare(&base)?;
        device.synchronize()?;
        let mut session = vae.spatial_session(&timestep, BUDGET_BYTES)?;
        let restored = stored.is_some();
        if let Some(entry) = stored {
            session.restore(entry.tiles)?;
        }
        let start = Instant::now();
        let (prior, warm) = session.decode(&prepared_base, stream_tiles)?;
        device.synchronize()?;
        println!(
            "vae_revision=warm computed={} reused={} restored={restored} cache_bytes={} elapsed_ms={}",
            warm.computed,
            warm.reused,
            warm.cache_bytes,
            start.elapsed().as_millis()
        );
        let prior = if matches!(self.mode, Mode::Verify) || self.mask.is_some() {
            Some(prior.contiguous()?.to_device(&Device::Cpu)?)
        } else {
            None
        };
        if let Some(state) = persistence.filter(|_| !restored) {
            // Publish only original tiles, before the edited decode replaces any entry.
            state
                .cache
                .save(&base, &state.reference, &noise, session.export()?)?;
        }
        let start = Instant::now();
        let (video, counts) = session.decode(&updated, stream_tiles)?;
        device.synchronize()?;
        println!(
            "vae_revision=selective computed={} reused={} cache_bytes={} decode_ms={}",
            counts.computed,
            counts.reused,
            counts.cache_bytes,
            start.elapsed().as_millis()
        );
        drop(session);
        if matches!(self.mode, Mode::Verify) {
            let source = prior.as_ref().ok_or("missing VAE revision reference")?;
            let video = video.contiguous()?.to_device(&Device::Cpu)?;
            let start = Instant::now();
            let full = vae.decode(&updated, &timestep, false, stream_tiles)?;
            device.synchronize()?;
            println!(
                "vae_revision=full_verification decode_ms={}",
                start.elapsed().as_millis()
            );
            let full = full.contiguous()?.to_device(&Device::Cpu)?;
            let mut evidence = self
                .evidence
                .as_deref()
                .map(|dir| -> Result<_> {
                    fs::create_dir(dir)?;
                    Ok([
                        BufWriter::new(File::create_new(dir.join("original.rgb"))?),
                        BufWriter::new(File::create_new(dir.join("latent-edit.rgb"))?),
                    ])
                })
                .transpose()?;
            let mut changed = 0;
            for index in 0..video.dim(2)? {
                let bits = |clip: &Tensor| -> candle_core::Result<Vec<f32>> {
                    clip.i((0, .., index, .., ..))?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()
                };
                let selective = bits(&video)?;
                let complete = bits(&full)?;
                if selective
                    .iter()
                    .zip(&complete)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err(format!("VAE revision full parity failed at frame {index}").into());
                }
                let old = inference::frame_rgb(source, index)?;
                let new = inference::frame_rgb(&video, index)?;
                changed += old.iter().zip(&new).filter(|(a, b)| a != b).count();
                if let Some([original, revised]) = &mut evidence {
                    original.write_all(&old)?;
                    revised.write_all(&new)?;
                }
            }
            if let Some([original, revised]) = &mut evidence {
                original.flush()?;
                revised.flush()?;
                println!(
                    "vae_revision_evidence=rgb24 width={} height={} frames={}",
                    video.dim(4)?,
                    video.dim(3)?,
                    video.dim(2)?
                );
            }
            println!(
                "vae_revision=verified tensor_bit_parity=true changed_rgb_components={changed}"
            );
            return Ok((prior.filter(|_| self.mask.is_some()), video));
        }
        Ok((prior, video))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacement_preserves_every_unedited_cell_at_every_timestep() -> Result<()> {
        let shape = (1, 3, 2, 4, 5);
        let base = Tensor::zeros(shape, DType::F32, &Device::Cpu)?;
        let update = Tensor::ones(shape, DType::F32, &Device::Cpu)?;
        let edit = Region::parse("3,1,2,2", [4, 5])?;
        let output = edit.replace(&base, &update)?;
        let output = output.flatten_all()?.to_vec1::<f32>()?;
        for plane in output.as_chunks::<20>().0 {
            for (i, &cell) in plane.iter().enumerate() {
                let inside = (1..3).contains(&(i / 5)) && i % 5 >= 3;
                assert_eq!(cell, if inside { 1.0 } else { 0.0 });
            }
        }
        assert!(Region::parse("4,0,2,2", [4, 5]).is_err());
        assert!(Region::parse("0,0,0,2", [4, 5]).is_err());
        Ok(())
    }
}
