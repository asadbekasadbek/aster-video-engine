use candle_core::{DType, Device, Tensor};
use candle_video::models::ltx_video::weight_format::KeyRemapper;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn streaming() -> Result<bool> {
    match std::env::var("ASTER_WEIGHT_MODE").as_deref() {
        Ok("resident") => Ok(false),
        Ok("stream") | Err(std::env::VarError::NotPresent) => Ok(true),
        _ => Err("ASTER_WEIGHT_MODE must be stream or resident".into()),
    }
}

pub struct BlockFile {
    file: std::sync::Mutex<File>,
    group_limit: usize,
    metadata: aster_core::model::Inspection,
}

const BLOCK_PREFIX: &str = "model.diffusion_model.transformer_blocks.";

#[cfg(feature = "cuda")]
pub(crate) struct PackedGroup {
    offset: u64,
    pub bytes: usize,
    pub tensors: Vec<PackedTensor>,
}

#[cfg(feature = "cuda")]
pub(crate) struct PackedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset_elements: usize,
    pub elements: usize,
}

impl BlockFile {
    pub fn open(path: &Path, group_limit: usize) -> Result<Self> {
        let mut file = File::open(path)?;
        let metadata = aster_core::model::inspect(&mut file)?;
        Ok(Self {
            file: std::sync::Mutex::new(file),
            group_limit,
            metadata,
        })
    }

    /// Maximum retained BF16 payload for one transformer block, excluding activations.
    pub fn max_block_bytes(&self, layers: usize) -> Result<usize> {
        let mut sizes = vec![0usize; layers];
        for key in self.metadata.metadata.offset_keys() {
            let Some(path) = key.strip_prefix(BLOCK_PREFIX) else {
                continue;
            };
            let (index, _) = path.split_once('.').ok_or("invalid block tensor name")?;
            let size = sizes
                .get_mut(index.parse::<usize>()?)
                .ok_or("unexpected block index")?;
            let info = self
                .metadata
                .metadata
                .info(&key)
                .ok_or("missing block metadata")?;
            let bytes = info
                .shape
                .iter()
                .try_fold(2usize, |n, dim| n.checked_mul(*dim))
                .ok_or("block tensor size overflow")?;
            *size = size.checked_add(bytes).ok_or("block size overflow")?;
        }
        if sizes.is_empty() || sizes.contains(&0) {
            return Err("missing transformer blocks".into());
        }
        let largest = sizes.into_iter().max().ok_or("missing blocks")?;
        if largest > self.group_limit {
            return Err("transformer block exceeds weight budget".into());
        }
        Ok(largest)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn packed_groups(&self, layers: usize) -> Result<Option<Vec<PackedGroup>>> {
        if !cfg!(target_endian = "little") {
            return Ok(None);
        }
        let remapper = KeyRemapper::new();
        let mut groups = (0..layers).map(|_| Vec::new()).collect::<Vec<_>>();
        for key in self.metadata.metadata.offset_keys() {
            let Some(path) = key.strip_prefix(BLOCK_PREFIX) else {
                continue;
            };
            let (index, _) = path.split_once('.').ok_or("invalid block tensor name")?;
            let group = groups
                .get_mut(index.parse::<usize>()?)
                .ok_or("unexpected block index")?;
            let info = self
                .metadata
                .metadata
                .info(&key)
                .ok_or("missing block metadata")?;
            if info.dtype != safetensors::Dtype::BF16 {
                return Ok(None);
            }
            group.push((
                info.data_offsets,
                clean_weight_name(&remapper.remap_key(&key)).to_owned(),
                info.shape.clone(),
            ));
        }
        let mut packed = Vec::with_capacity(layers);
        for mut group in groups {
            group.sort_unstable_by_key(|(offset, _, _)| offset.0);
            let start = group.first().ok_or("missing transformer block")?.0.0;
            let mut end = start;
            let mut tensors = Vec::with_capacity(group.len());
            for ((left, right), name, shape) in group {
                // Preserve CUDA allocation alignment for every tensor view.
                if left != end || (left - start) % 256 != 0 || (right - left) % 2 != 0 {
                    return Ok(None);
                }
                tensors.push(PackedTensor {
                    name,
                    shape,
                    offset_elements: (left - start) / 2,
                    elements: (right - left) / 2,
                });
                end = right;
            }
            let bytes = end - start;
            if bytes == 0 || bytes > self.group_limit {
                return Err("packed block exceeds weight budget".into());
            }
            packed.push(PackedGroup {
                offset: 8 + self.metadata.header_bytes + start as u64,
                bytes,
                tensors,
            });
        }
        Ok(Some(packed))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn read_packed(&self, group: &PackedGroup, destination: &mut [u8]) -> Result<()> {
        if destination.len() != group.bytes {
            return Err("wrong packed block destination length".into());
        }
        let mut file = self.file.lock().map_err(|_| "checkpoint lock poisoned")?;
        file.seek(SeekFrom::Start(group.offset))?;
        file.read_exact(destination)?;
        Ok(())
    }

    pub fn builder(
        &self,
        index: Option<usize>,
        device: &Device,
    ) -> Result<candle_nn::VarBuilder<'static>> {
        Ok(candle_nn::VarBuilder::from_tensors(
            self.tensors(index, device)?,
            DType::BF16,
            device,
        ))
    }

    pub fn tensors(
        &self,
        index: Option<usize>,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let scope = index.map_or(Scope::Shared, |i| {
            Scope::Block(format!("{BLOCK_PREFIX}{i}."))
        });
        let mut file = self.file.lock().map_err(|_| "checkpoint lock poisoned")?;
        load_from(
            &mut *file,
            &self.metadata,
            scope,
            DType::BF16,
            device,
            self.group_limit,
        )
    }
}

fn clean_weight_name(name: &str) -> &str {
    name.strip_prefix("vae.")
        .or_else(|| name.strip_prefix("model.diffusion_model."))
        .or_else(|| name.strip_prefix("transformer."))
        .unwrap_or(name)
}

enum Scope {
    Vae,
    Encoder,
    Decoder,
    Dit,
    Shared,
    Block(String),
}
impl Scope {
    fn accepts(&self, key: &str) -> bool {
        match self {
            Self::Vae => key.starts_with("vae."),
            Self::Encoder => {
                key.starts_with("vae.encoder.") || key.starts_with("vae.per_channel_statistics.")
            }
            Self::Decoder => {
                key.starts_with("vae.decoder.") || key.starts_with("vae.per_channel_statistics.")
            }
            Self::Dit => key.starts_with("model.diffusion_model."),
            Self::Shared => {
                Self::Dit.accepts(key)
                    && !key.starts_with("model.diffusion_model.transformer_blocks.")
            }
            Self::Block(prefix) => key.starts_with(prefix),
        }
    }
}

pub fn verify(path: &Path, size: u64, expected: &str) -> Result<()> {
    verify_with_io(path, size, expected, false)
}

pub(crate) fn verify_with_io(path: &Path, size: u64, expected: &str, uncached: bool) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    if uncached {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            options.custom_flags(FILE_FLAG_NO_BUFFERING);
        }
        #[cfg(not(windows))]
        return Err("uncached verification experiment requires Windows".into());
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != size {
        return Err(format!("wrong file type or size: {}", path.display()).into());
    }
    let mut hash = Sha256::new();
    const CHUNK: usize = 1024 * 1024;
    // The tested NTFS volumes have 512-byte logical and 4096-byte physical sectors.
    // Keep the read size, file position and heap buffer aligned to 4096 bytes.
    let alignment = if uncached { 4096 } else { 1 };
    let mut allocation = vec![0u8; CHUNK + alignment - 1];
    let offset = allocation.as_ptr().align_offset(alignment);
    let buffer = &mut allocation[offset..offset + CHUNK];
    let mut remaining = size;
    while remaining != 0 {
        let needed = remaining.min(CHUNK as u64) as usize;
        if uncached {
            let request = needed.next_multiple_of(alignment);
            let actual = file.read(&mut buffer[..request])?;
            if actual != needed {
                return Err(format!("short or changed direct read: {}", path.display()).into());
            }
        } else {
            file.read_exact(&mut buffer[..needed])?;
        }
        hash.update(&buffer[..needed]);
        remaining -= needed as u64;
    }
    if file.metadata()?.len() != size {
        return Err(format!("file size changed during verification: {}", path.display()).into());
    }
    if format!("{:x}", hash.finalize()) != expected {
        return Err(format!("SHA-256 mismatch: {}", path.display()).into());
    }
    Ok(())
}

pub fn vae_half(
    path: &Path,
    encoder: bool,
    device: &Device,
) -> Result<candle_nn::VarBuilder<'static>> {
    let mut file = File::open(path)?;
    let index = aster_core::model::inspect(&mut file)?;
    let scope = if encoder {
        Scope::Encoder
    } else {
        Scope::Decoder
    };
    let map = load_from(
        &mut file,
        &index,
        scope,
        DType::BF16,
        device,
        crate::inference::WEIGHT_LIMIT,
    )?;
    Ok(candle_nn::VarBuilder::from_tensors(
        map,
        DType::BF16,
        device,
    ))
}

/// Reads ONLY selected component payloads, one tensor at a time. Retained GPU
/// weight bytes and a 256 MiB single-tensor bound are checked before allocation.
/// Backend activation/workspace overhead is additional, not enforced by this cap.
pub fn load(
    path: &Path,
    vae: bool,
    dtype: DType,
    device: &Device,
    limit: usize,
) -> Result<HashMap<String, Tensor>> {
    let mut file = File::open(path)?;
    let inspection = aster_core::model::inspect(&mut file)?;
    load_from(
        &mut file,
        &inspection,
        if vae { Scope::Vae } else { Scope::Dit },
        dtype,
        device,
        limit,
    )
}

fn load_from(
    reader: &mut (impl Read + Seek),
    inspection: &aster_core::model::Inspection,
    scope: Scope,
    dtype: DType,
    device: &Device,
    limit: usize,
) -> Result<HashMap<String, Tensor>> {
    let remapper = KeyRemapper::new();
    let mut total = 0_usize;
    let mut selected = Vec::new();
    for key in inspection.metadata.offset_keys() {
        if scope.accepts(&key) {
            let info = inspection
                .metadata
                .info(&key)
                .ok_or("missing tensor metadata")?;
            let input_dtype = match info.dtype {
                safetensors::Dtype::F32 => DType::F32,
                safetensors::Dtype::F16 => DType::F16,
                safetensors::Dtype::BF16 => DType::BF16,
                _ => return Err("unsupported weight dtype; no implicit FP8 conversion".into()),
            };
            let bytes = info.data_offsets.1 - info.data_offsets.0;
            if bytes > 256 * 1024 * 1024 {
                return Err("single weight tensor exceeds 256 MiB staging budget".into());
            }
            let retained = (bytes / input_dtype.size_in_bytes())
                .checked_mul(dtype.size_in_bytes())
                .ok_or("weight size overflow")?;
            total = total
                .checked_add(retained)
                .ok_or("weight budget overflow")?;
            if total > limit {
                return Err("component exceeds configured weight budget".into());
            }
            selected.push((key, input_dtype));
        }
    }
    if selected.is_empty() {
        return Err("selected model component is absent".into());
    }
    let mut tensors = HashMap::new();
    let mut residency = aster_core::residency::Manager::new([0, 512 * 1024 * 1024, limit]);
    let profile = matches!(&scope, Scope::Block(_))
        && device.is_cpu()
        && crate::telemetry::weight_io_profiling();
    let mut allocation_us = 0;
    let mut read_us = 0;
    let mut tensor_us = 0;
    for (id, (key, input_dtype)) in selected.into_iter().enumerate() {
        let info = inspection
            .metadata
            .info(&key)
            .ok_or("missing tensor metadata")?;
        let allocation_start = profile.then(std::time::Instant::now);
        let mut raw = vec![0; info.data_offsets.1 - info.data_offsets.0];
        if let Some(start) = allocation_start {
            allocation_us += start.elapsed().as_micros();
        }
        let read_start = profile.then(std::time::Instant::now);
        reader.seek(SeekFrom::Start(
            8 + inspection.header_bytes + info.data_offsets.0 as u64,
        ))?;
        reader.read_exact(&mut raw)?;
        if let Some(start) = read_start {
            read_us += start.elapsed().as_micros();
        }
        let tensor_start = profile.then(std::time::Instant::now);
        let retained = raw.len() / input_dtype.size_in_bytes() * dtype.size_in_bytes();
        let transfer = move || -> Result<Tensor> {
            if input_dtype == dtype {
                return Ok(Tensor::from_raw_buffer(&raw, dtype, &info.shape, device)?);
            }
            let source = Tensor::from_raw_buffer(&raw, input_dtype, &info.shape, &Device::Cpu)?;
            drop(raw);
            Ok(source.to_dtype(dtype)?.to_device(device)?)
        };
        let tensor = if device.is_cuda() {
            use aster_core::residency::{Resource, Tier};
            residency.register(Resource {
                id: id as u32,
                bytes: retained,
                tier: Tier::Ram,
            })?;
            residency.transfer_value(id as u32, Tier::Vram, 0, |_, _| -> Result<Tensor> {
                let destination = transfer()?;
                device.synchronize()?;
                Ok(destination)
            })?
        } else {
            transfer()?
        };
        let remapped = remapper.remap_key(&key);
        let clean = clean_weight_name(&remapped);
        if tensors.insert(clean.to_owned(), tensor).is_some() {
            return Err("duplicate remapped tensor key".into());
        }
        if let Some(start) = tensor_start {
            tensor_us += start.elapsed().as_micros();
        }
    }
    if profile {
        println!(
            "profile_weight_cpu payload_bytes={total} allocation_us={allocation_us} read_us={read_us} tensor_us={tensor_us}"
        );
    }
    println!(
        "stage={} weight_payload_bytes={total}",
        match scope {
            Scope::Vae => "vae_load",
            Scope::Encoder => "vae_encoder_load",
            Scope::Decoder => "vae_decoder_load",
            Scope::Dit => "dit_load",
            Scope::Shared => "dit_shared",
            Scope::Block(_) => "dit_block",
        }
    );
    if device.is_cuda() {
        println!(
            "residency_scope=component_weight_transfer reserved_peak_bytes={:?} resident_bytes={:?}",
            residency.reserved_peak(),
            residency.used()
        );
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    #[test]
    fn uncached_verification_hashes_unaligned_file_tail() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let bytes = std::fs::read(&path)?;
        assert_ne!(bytes.len() % 4096, 0);
        let expected = format!("{:x}", Sha256::digest(&bytes));
        verify_with_io(&path, bytes.len() as u64, &expected, true)?;
        assert!(verify_with_io(&path, bytes.len() as u64, "invalid", true).is_err());
        Ok(())
    }
    #[test]
    fn cache_budget_counts_retained_bf16_bytes_and_rejects_missing_blocks() {
        let header = r#"{"model.diffusion_model.transformer_blocks.0.w":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"model.diffusion_model.transformer_blocks.1.w":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend([0u8; 16]);
        let metadata = aster_core::model::inspect(&mut std::io::Cursor::new(bytes)).unwrap();
        let mut checkpoint = BlockFile {
            file: std::sync::Mutex::new(File::open(std::env::current_exe().unwrap()).unwrap()),
            metadata,
            group_limit: 6,
        };
        assert_eq!(checkpoint.max_block_bytes(2).unwrap(), 6);
        assert!(checkpoint.max_block_bytes(3).is_err());
        assert!(checkpoint.max_block_bytes(1).is_err());
        checkpoint.group_limit = 5;
        assert!(checkpoint.max_block_bytes(2).is_err());
    }

    #[test]
    fn disk_groups_partition_shared_and_indexed_weights() {
        let block = Scope::Block("model.diffusion_model.transformer_blocks.1.".into());
        let one = "model.diffusion_model.transformer_blocks.1.attn1.to_k.weight";
        let ten = "model.diffusion_model.transformer_blocks.10.attn1.to_k.weight";
        assert!(block.accepts(one));
        assert!(!block.accepts(ten));
        assert!(!Scope::Shared.accepts(one));
        assert!(Scope::Shared.accepts("model.diffusion_model.proj_out.bias"));
        assert!(!Scope::Shared.accepts("vae.decoder.weight"));
    }
    #[test]
    fn loads_only_selected_component_and_enforces_budget() {
        // VAE time embeddings must not match the transformer's broad upstream heuristic.
        let header = r#"{"model.diffusion_model.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"vae.time_embed.w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(3_f32.to_le_bytes());
        bytes.extend(7_f32.to_le_bytes());
        let mut reader = std::io::Cursor::new(bytes);
        let metadata = aster_core::model::inspect(&mut reader).unwrap();
        let tensors = load_from(
            &mut reader,
            &metadata,
            Scope::Dit,
            DType::F32,
            &Device::Cpu,
            4,
        )
        .unwrap();
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors["w"].to_vec1::<f32>().unwrap(), [3.]);
        let tensors = load_from(
            &mut reader,
            &metadata,
            Scope::Vae,
            DType::F32,
            &Device::Cpu,
            4,
        )
        .unwrap();
        assert_eq!(tensors["time_embed.w"].to_vec1::<f32>().unwrap(), [7.]);
        assert!(
            load_from(
                &mut reader,
                &metadata,
                Scope::Dit,
                DType::F32,
                &Device::Cpu,
                3
            )
            .is_err()
        );
    }
}
