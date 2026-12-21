//! Bounded disk caches for the source state and the most recent edit latent.
use super::scene_cache::{field, file_digest};
use crate::{vae_half::CachedTiles, weights::Result};
use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const MAGIC: &[u8; 8] = b"ASTREV01";
const HEADER: usize = 72;
const FILE_LIMIT: usize = 144 * 1024 * 1024;
const CANDIDATE_LIMIT: usize = 4 * 1024 * 1024;

pub(crate) struct Cache {
    record: Record,
    shape: [usize; 5],
}

pub(crate) struct Candidate {
    record: Record,
    shape: [usize; 5],
}

struct Record {
    path: PathBuf,
    key: [u8; 32],
    limit: usize,
    label: &'static str,
}

pub(crate) struct Source<'a> {
    pub prompt: &'a str,
    pub image_digest: &'a [u8],
    pub profile: &'a str,
    pub model_digest: &'a str,
    pub seed: u64,
    pub size: [usize; 2],
    pub frames: usize,
}

pub(crate) struct Entry {
    pub base: Tensor,
    pub reference: Tensor,
    pub noise: Tensor,
    pub tiles: CachedTiles,
}

fn runtime_option(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    !name.starts_with("ASTER_EXPERIMENT_VAE_REVISION")
        && (["ASTER_", "CUDA_", "CUBLAS_", "CUDNN_", "NVIDIA_", "RAYON_"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            || name == "PATH")
}

#[cfg(feature = "cuda")]
fn gpu_identity(device: &Device) -> Result<Vec<u8>> {
    let stream = device.as_cuda_device()?.cuda_stream();
    let uuid = stream.context().uuid().map_err(candle_core::Error::wrap)?;
    let mut id = String::from("GPU-");
    for (i, byte) in uuid.bytes.iter().enumerate() {
        use std::fmt::Write;
        if [4, 6, 8, 10].contains(&i) {
            id.push('-');
        }
        write!(id, "{:02x}", *byte as u8)?;
    }
    let mut command = std::process::Command::new("nvidia-smi");
    command.args([
        "--id",
        &id,
        "--query-gpu=uuid,driver_version",
        "--format=csv,noheader",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command.output()?;
    if !output.status.success() || !std::str::from_utf8(&output.stdout)?.starts_with(&id) {
        return Err("unable to fingerprint the revision CUDA device".into());
    }
    Ok(output.stdout)
}

#[cfg(not(feature = "cuda"))]
fn gpu_identity(_device: &Device) -> Result<Vec<u8>> {
    Err("revision caching requires CUDA".into())
}

impl Source<'_> {
    fn key(&self, hash: &mut Sha256) {
        field(hash, self.prompt.as_bytes());
        field(hash, self.image_digest);
        field(hash, self.profile.as_bytes());
        field(hash, self.model_digest.as_bytes());
        field(hash, &self.seed.to_le_bytes());
        for n in [self.size[0], self.size[1], self.frames] {
            field(hash, &(n as u64).to_le_bytes());
        }
    }
}

impl Cache {
    pub fn new(
        path: &Path,
        source: Source<'_>,
        models: &Path,
        ffmpeg: &Path,
        device: &Device,
    ) -> Result<Self> {
        let mut hash = Sha256::new();
        field(&mut hash, MAGIC);
        source.key(&mut hash);
        field(&mut hash, &file_digest(&std::env::current_exe()?)?);
        field(&mut hash, &file_digest(ffmpeg)?);
        field(
            &mut hash,
            &file_digest(&models.join("text_encoder_gguf/tokenizer.json"))?,
        );
        field(&mut hash, &gpu_identity(device)?);
        field(
            &mut hash,
            &(candle_core::utils::get_num_threads() as u64).to_le_bytes(),
        );
        match file_digest(Path::new(".env")) {
            Ok(digest) => field(&mut hash, &digest),
            Err(e) if e.kind() == io::ErrorKind::NotFound => field(&mut hash, &[]),
            Err(e) => return Err(e.into()),
        }
        if let Some((path, scale)) = crate::lora::request() {
            field(&mut hash, &file_digest(Path::new(path))?);
            field(&mut hash, &scale.to_le_bytes());
        }
        let mut environment: Vec<_> = std::env::vars_os()
            .filter(|(name, _)| runtime_option(&name.to_string_lossy()))
            .collect();
        environment.sort();
        for (name, value) in environment {
            field(&mut hash, name.as_encoded_bytes());
            field(&mut hash, value.as_encoded_bytes());
        }
        Ok(Self {
            record: Record {
                path: path.join("source.aster-revision"),
                key: hash.finalize().into(),
                limit: FILE_LIMIT,
                label: "revision_cache",
            },
            shape: [
                1,
                128,
                (source.frames - 1) / 8 + 1,
                source.size[0] / 32,
                source.size[1] / 32,
            ],
        })
    }

    pub fn load(&self) -> Result<Option<Entry>> {
        self.record.load(|payload| self.decode(payload))
    }

    fn decode(&self, payload: &[u8]) -> Result<Entry> {
        let mut data = candle_core::safetensors::load_buffer(payload, &Device::Cpu)?;
        let mut reference_shape = self.shape;
        reference_shape[2] = 1;
        let mut take = |name, shape, dtype| -> Result<Tensor> {
            let tensor = data.remove(name).ok_or_else(|| format!("missing {name}"))?;
            if tensor.dims() != shape || tensor.dtype() != dtype {
                return Err(format!("invalid {name} dimensions or type").into());
            }
            Ok(tensor)
        };
        Ok(Entry {
            base: take("base", self.shape, DType::F32)?,
            reference: take("reference", reference_shape, DType::F32)?,
            noise: take("noise", self.shape, DType::F32)?,
            tiles: CachedTiles::import(data, self.shape)?,
        })
    }

    pub fn save(
        &self,
        base: &Tensor,
        reference: &Tensor,
        noise: &Tensor,
        mut tiles: HashMap<String, Tensor>,
    ) -> Result<()> {
        let start = Instant::now();
        for (key, value) in [("base", base), ("reference", reference), ("noise", noise)] {
            tiles.insert(key.to_owned(), value.to_device(&Device::Cpu)?.contiguous()?);
        }
        self.record
            .save(&safetensors::tensor::serialize(&tiles, None)?, start)
    }

    pub fn candidate(&self, prompt: &str, reference: &Tensor) -> Result<Candidate> {
        let mut hash = Sha256::new();
        field(&mut hash, b"revision-candidate-v1");
        field(&mut hash, &self.record.key);
        field(&mut hash, prompt.as_bytes());
        let reference = reference
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for value in reference {
            hash.update(value.to_le_bytes());
        }
        Ok(Candidate {
            record: Record {
                path: self.record.path.with_file_name("candidate.aster-revision"),
                key: hash.finalize().into(),
                limit: CANDIDATE_LIMIT,
                label: "revision_candidate_cache",
            },
            shape: self.shape,
        })
    }
}

impl Candidate {
    pub fn load(&self) -> Result<Option<Tensor>> {
        self.record.load(|payload| self.decode(payload))
    }

    fn decode(&self, payload: &[u8]) -> Result<Tensor> {
        let mut data = candle_core::safetensors::load_buffer(payload, &Device::Cpu)?;
        let latent = data.remove("latent").ok_or("missing edit latent")?;
        if !data.is_empty() {
            return Err("unexpected tensors in the edit latent cache".into());
        }
        self.validate(&latent)?;
        Ok(latent)
    }

    pub fn save(&self, latent: &Tensor) -> Result<()> {
        let start = Instant::now();
        let latent = latent.to_device(&Device::Cpu)?.contiguous()?;
        self.validate(&latent)?;
        let data = [("latent", latent)];
        self.record
            .save(&safetensors::tensor::serialize(data, None)?, start)
    }

    fn validate(&self, latent: &Tensor) -> Result<()> {
        if latent.dims() != self.shape || latent.dtype() != DType::F32 {
            return Err("invalid edit latent shape or precision".into());
        }
        if !latent
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|value| value.is_finite())
        {
            return Err("invalid nonfinite edit latent".into());
        }
        Ok(())
    }
}

impl Record {
    fn load<T>(&self, decode: impl FnOnce(&[u8]) -> Result<T>) -> Result<Option<T>> {
        let start = Instant::now();
        let label = self.label;
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                println!("{label}=miss reason=absent");
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        };
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err("revision cache must be a regular file".into());
        }
        let entry = self
            .read(io::BufReader::new(file), metadata.len())
            .and_then(|payload| payload.map(|data| decode(&data)).transpose());
        match entry {
            Ok(Some(entry)) => {
                println!(
                    "{label}=hit bytes={} read_ms={}",
                    metadata.len(),
                    start.elapsed().as_millis()
                );
                Ok(Some(entry))
            }
            Ok(None) => {
                println!("{label}=miss reason=incompatible_or_damaged_header");
                Ok(None)
            }
            Err(e) => {
                println!("{label}=miss reason=invalid_payload detail={e}");
                Ok(None)
            }
        }
    }

    fn read(&self, mut reader: impl Read, len: u64) -> Result<Option<Vec<u8>>> {
        if !(HEADER as u64..=self.limit as u64).contains(&len) {
            return Ok(None);
        }
        let mut header = [0; HEADER];
        reader.read_exact(&mut header)?;
        if &header[..8] != MAGIC || header[8..40] != self.key {
            return Ok(None);
        }
        let mut payload = vec![0_u8; len as usize - HEADER];
        reader.read_exact(&mut payload)?;
        if Sha256::digest(&payload)[..] != header[40..] {
            return Err("revision cache checksum mismatch".into());
        }
        Ok(Some(payload))
    }

    fn save(&self, payload: &[u8], start: Instant) -> Result<()> {
        if payload.len() + HEADER > self.limit {
            return Err("revision cache exceeds its disk budget".into());
        }
        if let Some(dir) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let temporary = self
            .path
            .with_extension(format!("{}.{}.tmp", std::process::id(), nonce));
        let mut file = File::create_new(&temporary)?;
        let result = self
            .write(&mut file, payload)
            .and_then(|()| file.sync_all());
        drop(file);
        if let Err(e) = result.and_then(|()| fs::rename(&temporary, &self.path)) {
            let _ = fs::remove_file(temporary);
            return Err(e.into());
        }
        println!(
            "{}=saved bytes={} write_ms={}",
            self.label,
            HEADER + payload.len(),
            start.elapsed().as_millis()
        );
        Ok(())
    }

    fn write(&self, mut file: impl Write, payload: &[u8]) -> io::Result<()> {
        file.write_all(MAGIC)?;
        file.write_all(&self.key)?;
        file.write_all(&Sha256::digest(payload))?;
        file.write_all(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_key_changes_with_inputs_and_excludes_edit_controls() {
        let mut source = Source {
            prompt: "original",
            image_digest: &[42; 32],
            profile: "reference960-fullvae",
            model_digest: "model-hash",
            seed: 42,
            size: [960, 544],
            frames: 25,
        };
        let key = |source: &Source<'_>| {
            let mut hash = Sha256::new();
            source.key(&mut hash);
            hash.finalize()
        };
        let original = key(&source);
        source.seed += 1;
        assert_ne!(original, key(&source));
        source.seed -= 1;
        source.prompt = "different original";
        assert_ne!(original, key(&source));
        source.prompt = "original";
        source.image_digest = &[43; 32];
        assert_ne!(original, key(&source));
        source.image_digest = &[42; 32];
        source.size.swap(0, 1);
        assert_ne!(original, key(&source));
        assert!(!runtime_option("ASTER_EXPERIMENT_VAE_REVISION_PROMPT"));
        assert!(!runtime_option("ASTER_EXPERIMENT_VAE_REVISION_MASK"));
        assert!(!runtime_option("ASTER_EXPERIMENT_VAE_REVISION_REGION"));
        assert!(runtime_option("ASTER_EXPERIMENT_VAE_STREAM_TILES"));
        assert!(runtime_option("CUBLAS_WORKSPACE_CONFIG"));
    }

    #[test]
    fn cache_checks_key_checksum_and_tile_shapes() -> Result<()> {
        let shape = [1, 128, 2, 1, 1];
        let device = &Device::Cpu;
        let cache = Cache {
            record: Record {
                path: PathBuf::new(),
                key: [42; 32],
                limit: FILE_LIMIT,
                label: "revision_cache",
            },
            shape,
        };
        let mut tensors = HashMap::from([
            ("base", Tensor::full(-0.5_f32, shape.as_slice(), device)?),
            (
                "reference",
                Tensor::full(0.25_f32, (1, 128, 1, 1, 1), device)?,
            ),
            ("noise", Tensor::full(0.75_f32, shape.as_slice(), device)?),
            ("0.0.input", Tensor::zeros(256, DType::U32, device)?),
            (
                "0.0.decoded",
                Tensor::zeros((1, 3, 9, 32, 32), DType::BF16, device)?,
            ),
        ]);
        let serialize = |tensors: &HashMap<&str, Tensor>| -> Result<_> {
            let mut output = Vec::new();
            cache
                .record
                .write(&mut output, &safetensors::tensor::serialize(tensors, None)?)?;
            Ok(output)
        };
        let read = |data: &[u8], len| -> Result<_> {
            cache
                .record
                .read(data, len)?
                .map(|payload| cache.decode(&payload))
                .transpose()
        };
        let mut data = serialize(&tensors)?;
        let entry = read(&data, data.len() as u64)?.ok_or("missing decoded cache")?;
        assert_eq!(entry.base.flatten_all()?.to_vec1::<f32>()?, vec![-0.5; 256]);
        assert_eq!(
            entry.reference.flatten_all()?.to_vec1::<f32>()?,
            vec![0.25; 128]
        );
        assert_eq!(
            entry.noise.flatten_all()?.to_vec1::<f32>()?,
            vec![0.75; 256]
        );
        data[8] ^= 1;
        assert!(read(&data, data.len() as u64)?.is_none());
        data[8] ^= 1;
        let last = data.len() - 1;
        data[last] ^= 1;
        assert!(read(&data, data.len() as u64).is_err());
        assert!(read(&data[..last], data.len() as u64).is_err());
        tensors.insert(
            "0.0.decoded",
            Tensor::zeros((1, 3, 9, 32, 31), DType::BF16, device)?,
        );
        let data = serialize(&tensors)?;
        assert!(read(&data, data.len() as u64).is_err());
        Ok(())
    }

    #[test]
    fn candidate_keys_bind_the_source_prompt_and_exact_reference() -> Result<()> {
        let shape = [1, 128, 2, 1, 1];
        let mut cache = Cache {
            record: Record {
                path: PathBuf::from("source.aster-revision"),
                key: [42; 32],
                limit: FILE_LIMIT,
                label: "revision_cache",
            },
            shape,
        };
        let d = &Device::Cpu;
        let reference = Tensor::full(0.25_f32, (1, 128, 1, 1, 1), d)?;
        let different_reference = (&reference * 2.0)?;
        let candidate = cache.candidate("edit", &reference)?;
        let latent = Tensor::full(-0.0_f32, shape.as_slice(), d)?;
        let payload = safetensors::tensor::serialize([("latent", &latent)], None)?;
        let mut record = Vec::new();
        candidate.record.write(&mut record, &payload)?;
        let len = record.len() as u64;
        for different in [
            cache.candidate("another edit", &reference)?,
            cache.candidate("edit", &different_reference)?,
            {
                cache.record.key[0] ^= 1;
                cache.candidate("edit", &reference)?
            },
        ] {
            assert!(different.record.read(&record[..], len)?.is_none());
        }
        let data = candidate
            .record
            .read(&record[..], len)?
            .ok_or("missing edit latent payload")?;
        let extracted = candidate.decode(&data)?;
        assert_eq!(
            extracted
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            vec![(-0.0_f32).to_bits(); 256]
        );
        let invalid = Tensor::full(f32::NAN, shape.as_slice(), d)?;
        assert!(candidate.validate(&invalid).is_err());
        assert!(candidate.validate(&reference).is_err());
        record[HEADER] ^= 1;
        assert!(candidate.record.read(&record[..], len).is_err());
        assert!(
            candidate
                .record
                .read(&[][..], CANDIDATE_LIMIT as u64 + 1)?
                .is_none()
        );
        Ok(())
    }
}
