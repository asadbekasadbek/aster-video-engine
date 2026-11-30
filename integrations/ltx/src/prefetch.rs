//! Optional CPU read-ahead and cross-step GPU weight caching for streamed DiT.
use crate::weights::{BlockFile, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::{
    collections::HashMap,
    io::Read,
    path::Path,
    sync::{Arc, Mutex, mpsc},
    thread,
};

type Builder = VarBuilder<'static>;
type Packet = std::result::Result<(usize, BlockData), String>;
enum BlockData {
    Tensors(HashMap<String, Tensor>),
    #[cfg(feature = "cuda")]
    Packed(crate::packed_weights::PackedBlock),
}
const SWITCH: &str = "ASTER_PREFETCH";
const RAM: &str = "ASTER_PREFETCH_RAM_PERCENT";
const VRAM: &str = "ASTER_PREFETCH_VRAM_PERCENT";
const PACKED: &str = "ASTER_EXPERIMENT_PACKED_BLOCK_WEIGHTS";
const OVERLAP: &str = "ASTER_EXPERIMENT_PACKED_OVERLAP";
const MIB: usize = 1024 * 1024;
// Same hard per-group payload limit as BlockFile.
const SMALL_BLOCK_LIMIT: usize = 256 * MIB;

fn file_values(contents: &str) -> HashMap<&str, &str> {
    contents
        .trim_start_matches('\u{feff}')
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split('#').next()?.split_once('=')?;
            let key = key.trim();
            matches!(
                key,
                SWITCH
                    | RAM
                    | VRAM
                    | PACKED
                    | OVERLAP
                    | "ASTER_PREFETCH_EXACT_SLOTS"
                    | "ASTER_QUALITY_PROFILE"
            )
            .then_some((key, value.trim()))
        })
        .collect()
}

fn setting(file: &HashMap<&str, &str>, name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(file.get(name).map(|s| s.to_string())),
        Err(e) => Err(e.into()),
    }
}

fn percentage(name: &str, value: Option<&str>, default: u8) -> Result<u8> {
    match value {
        Some(value) => value
            .parse::<u8>()
            .ok()
            .filter(|p| *p <= 100)
            .ok_or_else(|| format!("{name} must be an integer from 0 to 100").into()),
        None => Ok(default),
    }
}

fn allowance(free: usize, percent: u8, reserve: usize) -> usize {
    (free / 100 * usize::from(percent)).min(free.saturating_sub(reserve))
}

#[cfg(windows)]
pub(crate) fn free_ram() -> Result<usize> {
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        page_total: u64,
        page_free: u64,
        virtual_total: u64,
        virtual_free: u64,
        extended: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status {
        length: size_of::<Status>() as u32,
        ..Default::default()
    };
    // SAFETY: full writable MEMORYSTATUSEX with its required size initialized.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(usize::try_from(status.available)?)
}
#[cfg(not(windows))]
pub(crate) fn free_ram() -> Result<usize> {
    Err("RAM prefetch measurement requires Windows; set ASTER_PREFETCH_RAM_PERCENT=0".into())
}

#[cfg(feature = "cuda")]
pub(crate) fn free_vram(device: &Device) -> Result<usize> {
    Ok(device
        .as_cuda_device()?
        .cuda_stream()
        .context()
        .mem_get_info()?
        .0)
}
#[cfg(not(feature = "cuda"))]
pub(crate) fn free_vram(_: &Device) -> Result<usize> {
    Err("GPU caching requires a CUDA build".into())
}

fn dotenv() -> Result<String> {
    let contents = match std::fs::File::open(".env") {
        Ok(file) => {
            let mut text = String::new();
            file.take(65537).read_to_string(&mut text)?;
            if text.len() > 65536 {
                return Err("Aster .env exceeds 64 KiB".into());
            }
            text
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    Ok(contents)
}

pub fn quality_profile() -> Result<Option<String>> {
    setting(&file_values(&dotenv()?), "ASTER_QUALITY_PROFILE")
}

pub struct Stream {
    file: Arc<BlockFile>,
    queue: usize,
    cache_slots: usize,
    cache: Mutex<HashMap<usize, Builder>>,
    #[cfg(feature = "cuda")]
    packed: Option<Arc<crate::packed_weights::Pool>>,
    #[cfg(feature = "cuda")]
    copy_stream: Option<Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>>,
}

impl Stream {
    pub fn open(path: &Path, device: &Device, layers: usize) -> Result<Self> {
        // Both the loader and the cache budget use this bound. A 13B block
        // contains 537,059,328 BF16 payload bytes, above the 2B limit.
        let slot = if layers == 48 {
            544 * MIB
        } else {
            SMALL_BLOCK_LIMIT
        };
        let contents = dotenv()?;
        let file = file_values(&contents);
        let enabled = match setting(&file, SWITCH)?.as_deref() {
            Some("1") => true,
            Some("0") | None => false,
            _ => return Err("ASTER_PREFETCH must be 0 or 1".into()),
        };
        let packed_requested = match setting(&file, PACKED)?.as_deref() {
            Some("1") => true,
            Some("0") | None => false,
            _ => return Err(format!("{PACKED} must be 0 or 1").into()),
        };
        let overlap_requested = match setting(&file, OVERLAP)?.as_deref() {
            Some("1") => true,
            Some("0") | None => false,
            _ => return Err(format!("{OVERLAP} must be 0 or 1").into()),
        };
        let checkpoint = BlockFile::open(path, slot)?;
        let (queue, cache_slots) = if enabled {
            let ram = percentage(RAM, setting(&file, RAM)?.as_deref(), 10)?;
            let gpu = percentage(VRAM, setting(&file, VRAM)?.as_deref(), 25)?;
            let host = if ram == 0 {
                0
            } else {
                allowance(free_ram()?, ram, 1024 * MIB)
            };
            let vram = if gpu == 0 {
                0
            } else {
                allowance(free_vram(device)?, gpu, 6144 * MIB)
            };
            // In addition to the queue: a producer, a consuming block and
            // temporary raw/converted tensor buffers during CPU deserialization.
            let queue = (host / slot).saturating_sub(4).min(layers);
            let gpu_slot = match setting(&file, "ASTER_PREFETCH_EXACT_SLOTS")?.as_deref() {
                Some("1") => checkpoint.max_block_bytes(layers)?,
                Some("0") | None => slot,
                _ => return Err("ASTER_PREFETCH_EXACT_SLOTS must be 0 or 1".into()),
            };
            let slots = (vram / gpu_slot).min(layers);
            println!(
                "prefetch=on ram_percent={ram} vram_percent={gpu} ram_budget_bytes={host} vram_budget_bytes={vram} queue_blocks={queue} gpu_cache_blocks={slots}"
            );
            (queue, slots)
        } else {
            (0, 0)
        };
        #[cfg(feature = "cuda")]
        let packed = if packed_requested && device.is_cuda() && queue > 0 {
            match checkpoint.packed_groups(layers)? {
                Some(groups) => match crate::packed_weights::Pool::new(device, groups) {
                    Ok(pool) => pool,
                    Err(error) => {
                        println!("packed_block_weights=fallback reason={error:?}");
                        None
                    }
                },
                None => None,
            }
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if packed_requested && packed.is_none() {
            println!("packed_block_weights=off");
        }
        #[cfg(not(feature = "cuda"))]
        if packed_requested {
            println!("packed_block_weights=off reason=non_cuda_build");
        }
        #[cfg(feature = "cuda")]
        let copy_stream = if overlap_requested
            && packed.is_some()
            && free_vram(device)? >= 6144 * MIB + (cache_slots + 2) * slot
        {
            Some(
                device
                    .as_cuda_device()?
                    .cuda_stream()
                    .context()
                    .new_stream()?,
            )
        } else {
            None
        };
        if overlap_requested {
            #[cfg(feature = "cuda")]
            println!(
                "packed_overlap={}",
                if copy_stream.is_some() { "on" } else { "off" }
            );
            #[cfg(not(feature = "cuda"))]
            println!("packed_overlap=off reason=non_cuda_build");
        }
        Ok(Self {
            file: Arc::new(checkpoint),
            queue,
            cache_slots,
            cache: Mutex::new(HashMap::new()),
            #[cfg(feature = "cuda")]
            packed,
            #[cfg(feature = "cuda")]
            copy_stream,
        })
    }

    pub fn shared(&self, device: &Device) -> Result<Builder> {
        self.file.builder(None, device)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn probe_transfer(
        &self,
        index: usize,
        device: &Device,
        compute: impl Fn() -> candle_core::Result<Tensor>,
    ) -> Result<()> {
        if free_ram()? < 1536 * MIB {
            return Err("insufficient available RAM for transfer probe".into());
        }
        crate::transfer_probe::run(
            self.file.tensors(Some(index), &Device::Cpu)?,
            device,
            compute,
        )
    }

    pub fn start(&self, indices: std::ops::Range<usize>, skip: &[usize]) -> Result<Option<Reader>> {
        if self.queue == 0 {
            return Ok(None);
        }
        let cache = self.cache.lock().map_err(|_| "weight cache poisoned")?;
        let indices: Vec<_> = indices
            .filter(|i| !skip.contains(i) && !cache.contains_key(i))
            .collect();
        if indices.is_empty() {
            return Ok(None);
        }
        let file = Arc::clone(&self.file);
        #[cfg(feature = "cuda")]
        let packed = self.packed.as_ref().map(|pool| pool.reader());
        #[cfg(feature = "cuda")]
        let producer_packed = packed.clone();
        let (send, recv) = mpsc::sync_channel(self.queue);
        let worker = thread::Builder::new()
            .name("aster-weight-reader".into())
            .spawn(move || {
                for index in indices {
                    let load_tensors = || {
                        file.tensors(Some(index), &Device::Cpu)
                            .map(|map| (index, BlockData::Tensors(map)))
                            .map_err(|e| e.to_string())
                    };
                    #[cfg(feature = "cuda")]
                    let packet = if let Some(packed) = &producer_packed {
                        match packed.read(&file, index) {
                            Ok(Some(block)) => Ok((index, BlockData::Packed(block))),
                            Ok(None) => break,
                            Err(error) => Err(error.to_string()),
                        }
                    } else {
                        load_tensors()
                    };
                    #[cfg(not(feature = "cuda"))]
                    let packet = load_tensors();
                    let failed = packet.is_err();
                    if send.send(packet).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Some(Reader {
            recv: Some(recv),
            worker: Some(worker),
            #[cfg(feature = "cuda")]
            packed,
        }))
    }

    pub fn block(&self, index: usize, device: &Device, reader: Option<&Reader>) -> Result<Builder> {
        if index < self.cache_slots
            && let Some(vb) = self
                .cache
                .lock()
                .map_err(|_| "weight cache poisoned")?
                .get(&index)
        {
            return Ok(vb.clone());
        }
        let vb = if let Some(reader) = reader {
            let profile = crate::telemetry::weight_io_profiling() && device.is_cuda();
            let wait = profile.then(std::time::Instant::now);
            let (received, data) = reader
                .recv
                .as_ref()
                .ok_or("closed weight queue")?
                .recv()??;
            if received != index {
                return Err("out-of-order prefetched block".into());
            }
            let wait_us = wait.map(|start| start.elapsed().as_micros());
            let upload = profile.then(std::time::Instant::now);
            let vb = match data {
                BlockData::Tensors(map) => {
                    let gpu = map
                        .into_iter()
                        .map(|(name, cpu)| Ok((name, cpu.to_device(device)?)))
                        .collect::<candle_core::Result<HashMap<_, _>>>()?;
                    VarBuilder::from_tensors(gpu, DType::BF16, device)
                }
                #[cfg(feature = "cuda")]
                BlockData::Packed(block) => block.upload(device)?,
            };
            if let Some(start) = upload {
                device.synchronize()?;
                println!(
                    "profile_weight_gpu queue_wait_us={} upload_us={}",
                    wait_us.unwrap_or_default(),
                    start.elapsed().as_micros()
                );
            }
            vb
        } else {
            self.file.builder(Some(index), device)?
        };
        if index < self.cache_slots {
            self.cache
                .lock()
                .map_err(|_| "weight cache poisoned")?
                .insert(index, vb.clone());
        }
        Ok(vb)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn stage_next(
        &self,
        index: usize,
        reader: Option<&Reader>,
    ) -> Result<Option<crate::packed_weights::PendingBlock>> {
        let (Some(copy), Some(reader)) = (&self.copy_stream, reader) else {
            return Ok(None);
        };
        if index < self.cache_slots
            && self
                .cache
                .lock()
                .map_err(|_| "weight cache poisoned")?
                .contains_key(&index)
        {
            return Ok(None);
        }
        let packet = match reader
            .recv
            .as_ref()
            .ok_or("closed weight queue")?
            .try_recv()
        {
            Ok(packet) => packet?,
            Err(mpsc::TryRecvError::Empty) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        match packet {
            (received, BlockData::Packed(block)) if received == index => {
                Ok(Some(block.begin(Arc::clone(copy))?))
            }
            _ => Err("out-of-order packed GPU prefetch".into()),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn finish_staged(
        &self,
        index: usize,
        device: &Device,
        pending: crate::packed_weights::PendingBlock,
    ) -> Result<Builder> {
        let start = crate::telemetry::weight_io_profiling().then(std::time::Instant::now);
        let vb = pending.finish(device)?;
        if let Some(start) = start {
            println!(
                "profile_weight_prefetched wait_us={}",
                start.elapsed().as_micros()
            );
        }
        if index < self.cache_slots {
            self.cache
                .lock()
                .map_err(|_| "weight cache poisoned")?
                .insert(index, vb.clone());
        }
        Ok(vb)
    }
}

pub struct Reader {
    recv: Option<mpsc::Receiver<Packet>>,
    worker: Option<thread::JoinHandle<()>>,
    #[cfg(feature = "cuda")]
    packed: Option<crate::packed_weights::PackedReader>,
}
impl Drop for Reader {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(packed) = &self.packed {
            packed.cancel();
        }
        // Unblock a full sender on early return before waiting for its exit.
        drop(self.recv.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dropping_reader_releases_a_blocked_producer() {
        let (sender, receiver) = mpsc::sync_channel(0);
        let (done, observed) = mpsc::channel();
        let worker = thread::spawn(move || {
            let cancelled = sender
                .send(Ok((0, BlockData::Tensors(HashMap::new()))))
                .is_err();
            done.send(cancelled).unwrap();
        });
        drop(Reader {
            recv: Some(receiver),
            worker: Some(worker),
            #[cfg(feature = "cuda")]
            packed: None,
        });
        assert!(observed.recv().unwrap());
    }
    #[test]
    fn reads_only_prefetch_keys_and_checks_percentages() {
        let v = file_values(
            "\u{feff}ASTER_PREFETCH=1\r\nIGNORED=yes\n ASTER_PREFETCH_RAM_PERCENT = 12 # comment\n",
        );
        assert_eq!(v.len(), 2);
        assert_eq!(v[SWITCH], "1");
        assert_eq!(percentage(RAM, Some(v[RAM]), 10).unwrap(), 12);
        assert_eq!(percentage(RAM, None, 10).unwrap(), 10);
        for invalid in ["-1", "101", "1.5", ""] {
            assert!(percentage(RAM, Some(invalid), 10).is_err());
        }
    }
    #[test]
    fn reads_default_quality_profile() {
        let options =
            file_values("# defaults\nASTER_QUALITY_PROFILE=reference13b-704-fullvae # portrait");
        assert_eq!(
            options.get("ASTER_QUALITY_PROFILE"),
            Some(&"reference13b-704-fullvae")
        );
    }

    #[test]
    fn allowances_preserve_headroom_and_respect_zero() {
        assert_eq!(allowance(1000, 25, 100), 250);
        assert_eq!(allowance(1000, 100, 400), 600);
        assert_eq!(allowance(100, 50, 400), 0);
        assert_eq!(allowance(1000, 0, 0), 0);
    }
}
