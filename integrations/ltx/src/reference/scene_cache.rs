use crate::{inference, weights::Result};
use aster_core::world::Snapshot;
use candle_core::{Device, Tensor};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

const PIXELS: usize = 3 * inference::WIDTH * inference::HEIGHT;
const MAGIC: &[u8; 8] = b"ASTSEQ01";
const HEADER_LEN: usize = MAGIC.len() + 2 * size_of::<Fingerprint>();
type Fingerprint = [u8; 32];

pub struct Cache<'a> {
    root: &'a Path,
    runtime: Fingerprint,
    frames: usize,
}

pub struct Segment {
    pub rgb: Vec<u8>,
    pub reference: Tensor,
}

pub(super) fn field(hash: &mut Sha256, value: &[u8]) {
    hash.update((value.len() as u64).to_le_bytes());
    hash.update(value);
}

pub(crate) fn file_digest(path: &Path) -> io::Result<Fingerprint> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash)?;
    Ok(hash.finalize().into())
}

fn reference_bytes(reference: &Tensor) -> Result<Vec<u8>> {
    Ok(reference
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect())
}

impl<'a> Cache<'a> {
    pub fn open(root: &'a Path, models: &Path, frames: usize) -> Result<Self> {
        // Call after verifying the pinned DiT/VAE/T5 weights. Hash the actual
        // tokenizer and executable, including the fixed model settings.
        let mut hash = Sha256::new();
        field(&mut hash, MAGIC);
        field(&mut hash, &file_digest(&std::env::current_exe()?)?);
        field(
            &mut hash,
            &file_digest(&models.join("text_encoder_gguf/tokenizer.json"))?,
        );
        field(
            &mut hash,
            &(candle_core::utils::get_num_threads() as u64).to_le_bytes(),
        );
        // Hash the physical CUDA identity and driver. Scope cache reuse to
        // a single visible GPU so the ordinal cannot be ambiguous.
        let mut query = Command::new("nvidia-smi");
        query.args(["--query-gpu=uuid,driver_version", "--format=csv,noheader"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            query.creation_flags(0x08000000);
        }
        let gpu = query.output()?;
        let identity = std::str::from_utf8(&gpu.stdout)?.trim();
        if !gpu.status.success()
            || identity.lines().count() != 1
            || !identity.starts_with("GPU-")
            || std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()
        {
            return Err("sequence cache requires one unremapped NVIDIA GPU".into());
        }
        field(&mut hash, identity.as_bytes());
        // The profile and weight solver can be selected through the
        // environment, including CUDA and BLAS runtime options.
        let mut environment = std::env::vars_os()
            .filter(|(name, _)| {
                let name = name.to_string_lossy().to_ascii_uppercase();
                ["ASTER_", "CUDA_", "CUBLAS_", "CUDNN_", "NVIDIA_"]
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
            })
            .collect::<Vec<_>>();
        environment.sort();
        for (name, value) in environment {
            field(&mut hash, name.as_encoded_bytes());
            field(&mut hash, value.as_encoded_bytes());
        }
        fs::create_dir_all(root)?;
        Ok(Self {
            root,
            runtime: hash.finalize().into(),
            frames,
        })
    }

    pub fn key(
        &self,
        text: &str,
        seed: u64,
        before: &Snapshot,
        after: &Snapshot,
        reference: Option<&Tensor>,
    ) -> Result<Fingerprint> {
        let mut hash = Sha256::new();
        field(&mut hash, &self.runtime);
        field(&mut hash, &(self.frames as u64).to_le_bytes());
        field(&mut hash, text.as_bytes());
        field(&mut hash, &seed.to_le_bytes());
        field(&mut hash, format!("{before:?}").as_bytes());
        field(&mut hash, format!("{after:?}").as_bytes());
        if let Some(reference) = reference {
            field(&mut hash, &reference_bytes(reference)?);
        }
        Ok(hash.finalize().into())
    }

    fn path(&self, key: Fingerprint) -> PathBuf {
        self.root.join(format!(
            "{:x}.segment",
            sha2::digest::Output::<Sha256>::from(key)
        ))
    }

    pub fn load(&self, key: Fingerprint) -> Result<Option<Segment>> {
        let mut file = match File::open(self.path(key)) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let expected = HEADER_LEN + PIXELS * (self.frames + size_of::<f32>());
        if file.metadata()?.len() != expected as u64 {
            return Ok(None);
        }
        self.read(key, &mut file)
    }

    fn read(&self, key: Fingerprint, mut reader: impl Read) -> Result<Option<Segment>> {
        let mut header = [0_u8; HEADER_LEN];
        let mut read_exact = |bytes: &mut [u8]| match reader.read_exact(bytes) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        };
        if !read_exact(&mut header)? {
            return Ok(None);
        }
        if &header[..8] != MAGIC || header[8..40] != key {
            return Ok(None);
        }
        let mut rgb = vec![0_u8; PIXELS * self.frames];
        let mut reference = vec![0_u8; PIXELS * size_of::<f32>()];
        if !read_exact(&mut rgb)? || !read_exact(&mut reference)? {
            return Ok(None);
        }
        let mut digest = Sha256::new();
        digest.update(&rgb);
        digest.update(&reference);
        if digest.finalize()[..] != header[40..] {
            return Ok(None);
        }
        let values: Vec<_> = reference
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if values.iter().any(|v| !(-1.0..=1.0).contains(v)) {
            return Ok(None);
        }
        let reference = Tensor::from_vec(
            values,
            (1, 3, 1, inference::HEIGHT, inference::WIDTH),
            &Device::Cpu,
        )?;
        Ok(Some(Segment { rgb, reference }))
    }

    pub fn save(&self, key: Fingerprint, segment: &Segment) -> Result<()> {
        static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
        let temp = self.root.join(format!(
            ".segment-{}-{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed),
        ));
        let mut file = File::create_new(&temp)?;
        let result = Self::write(&mut file, key, segment);
        let result = result.and_then(|()| Ok(file.sync_all()?));
        drop(file);
        let result = result.and_then(|()| Ok(fs::rename(&temp, self.path(key))?));
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }

    fn write(mut writer: impl Write, key: Fingerprint, segment: &Segment) -> Result<()> {
        let mut digest = Sha256::new();
        let reference = reference_bytes(&segment.reference)?;
        digest.update(&segment.rgb);
        digest.update(&reference);
        writer.write_all(MAGIC)?;
        writer.write_all(&key)?;
        writer.write_all(&digest.finalize())?;
        writer.write_all(&segment.rgb)?;
        writer.write_all(&reference)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_keys_follow_world_text_seed_and_neural_reference() -> Result<()> {
        let plan = aster_core::planner::plan(include_str!("../../../../examples/taxi.txt"))?;
        let before = plan.world.current().clone();
        let mut world = plan.world;
        let event = &plan.events[0];
        world.apply_scene(event.tick, &event.updates, Some(&event.relations), None)?;
        let after = world.current();
        let cache = Cache {
            root: Path::new(""),
            runtime: [0; 32],
            frames: 9,
        };
        let ref_a = Tensor::new(&[0.25_f32], &Device::Cpu)?;
        let ref_b = Tensor::new(&[0.2501_f32], &Device::Cpu)?;
        let key = cache.key("hail", 42, &before, after, Some(&ref_a))?;
        assert_eq!(key, cache.key("hail", 42, &before, after, Some(&ref_a))?);
        assert_ne!(key, cache.key("hail", 42, &before, after, None)?);
        assert_ne!(key, cache.key("hail", 42, &before, after, Some(&ref_b))?);
        assert_ne!(key, cache.key("hail", 43, &before, after, Some(&ref_a))?);
        assert_ne!(key, cache.key("wave", 42, &before, after, Some(&ref_a))?);
        assert_ne!(key, cache.key("hail", 42, &before, &before, Some(&ref_a))?);
        Ok(())
    }

    #[test]
    fn payload_roundtrip_rejects_wrong_keys_truncation_and_corruption() -> Result<()> {
        let frames = 9;
        let cache = Cache {
            root: Path::new(""),
            runtime: [0; 32],
            frames,
        };
        let segment = Segment {
            rgb: vec![170; PIXELS * frames],
            reference: Tensor::full(
                0.125_f32,
                (1, 3, 1, inference::HEIGHT, inference::WIDTH),
                &Device::Cpu,
            )?,
        };
        let key = [1; 32];
        let mut payload = Vec::new();
        Cache::write(&mut payload, key, &segment)?;
        let restored = cache
            .read(key, &payload[..])?
            .ok_or("missing saved segment")?;
        assert_eq!(restored.rgb, segment.rgb);
        assert_eq!(
            reference_bytes(&restored.reference)?,
            reference_bytes(&segment.reference)?
        );
        assert!(cache.read([2; 32], &payload[..])?.is_none());
        assert!(cache.read(key, &payload[..payload.len() - 1])?.is_none());
        payload[100] ^= 1;
        assert!(cache.read(key, &payload[..])?.is_none());
        Ok(())
    }
}
