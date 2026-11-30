use crate::weights::{BlockFile, PackedGroup, Result};
use candle_core::{
    DType, Device, Storage, Tensor,
    cuda_backend::{
        CudaStorage, CudaStorageSlice,
        cudarc::driver::{CudaSlice, CudaStream, PinnedHostSlice},
    },
    op::BackpropOp,
};
use candle_nn::VarBuilder;
use half::bf16;
use std::{
    collections::HashMap,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

type Buffer = PinnedHostSlice<bf16>;

pub(crate) struct Pool {
    groups: Vec<PackedGroup>,
    buffers: Mutex<Vec<Buffer>>,
    available: Condvar,
}

impl Pool {
    pub fn new(device: &Device, groups: Vec<PackedGroup>) -> Result<Option<Arc<Self>>> {
        let bytes = groups.first().ok_or("no packed weights")?.bytes;
        if groups.iter().any(|group| group.bytes != bytes) {
            return Ok(None);
        }
        let elements = bytes / size_of::<bf16>();
        let stream = device.as_cuda_device()?.cuda_stream();
        let mut buffers = Vec::with_capacity(2);
        for _ in 0..2 {
            // SAFETY: initialize the complete allocation before making a Rust
            // slice or submitting a transfer.
            let mut buffer = unsafe { stream.context().alloc_pinned::<bf16>(elements)? };
            let ptr = buffer.as_mut_ptr()?;
            unsafe { ptr.write_bytes(0, elements) };
            buffers.push(buffer);
        }
        println!(
            "packed_block_weights=on pinned_buffers=2 pinned_payload_bytes={}",
            bytes * 2
        );
        Ok(Some(Arc::new(Self {
            groups,
            buffers: Mutex::new(buffers),
            available: Condvar::new(),
        })))
    }

    pub fn reader(self: &Arc<Self>) -> PackedReader {
        PackedReader {
            pool: Arc::clone(self),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Clone)]
pub(crate) struct PackedReader {
    pool: Arc<Pool>,
    cancelled: Arc<AtomicBool>,
}

impl PackedReader {
    pub fn cancel(&self) {
        // The flag and its notification use the same lock as wait_while.
        let _guard = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
        self.cancelled.store(true, Ordering::Relaxed);
        self.pool.available.notify_all();
    }

    pub fn read(&self, file: &BlockFile, index: usize) -> Result<Option<PackedBlock>> {
        let mut buffers = self
            .pool
            .available
            .wait_while(
                self.pool
                    .buffers
                    .lock()
                    .map_err(|_| "pinned pool poisoned")?,
                |buffers| buffers.is_empty() && !self.cancelled.load(Ordering::Relaxed),
            )
            .map_err(|_| "pinned pool poisoned")?;
        if self.cancelled.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let buffer = buffers.pop().ok_or("pinned buffer unavailable")?;
        drop(buffers);
        let mut block = PackedBlock {
            index,
            lease: Lease {
                buffer: Some(buffer),
                pool: Arc::clone(&self.pool),
            },
        };
        let group = &self.pool.groups[index];
        let elements = block
            .lease
            .buffer
            .as_mut()
            .ok_or("missing pinned buffer")?
            .as_mut_slice()?;
        // SAFETY: BF16 accepts every bit pattern. The unique, fully initialized
        // slice covers exactly this block, and const layouts are little endian.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                elements.as_mut_ptr().cast::<u8>(),
                size_of_val(elements),
            )
        };
        let profile = crate::telemetry::weight_io_profiling();
        let start = profile.then(Instant::now);
        file.read_packed(group, bytes)?;
        if let Some(start) = start {
            println!(
                "profile_weight_cpu payload_bytes={} allocation_us=0 read_us={} tensor_us=0 packed=true",
                group.bytes,
                start.elapsed().as_micros(),
            );
        }
        println!("stage=dit_block weight_payload_bytes={}", group.bytes);
        Ok(Some(block))
    }
}

struct Lease {
    buffer: Option<Buffer>,
    pool: Arc<Pool>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut buffers = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
            buffers.push(buffer);
            self.pool.available.notify_one();
        }
    }
}

pub(crate) struct PackedBlock {
    index: usize,
    lease: Lease,
}

impl PackedBlock {
    pub fn upload(self, device: &Device) -> Result<VarBuilder<'static>> {
        let stream = device.as_cuda_device()?.cuda_stream();
        self.begin(stream)?.finish(device)
    }

    pub fn begin(mut self, stream: Arc<CudaStream>) -> Result<PendingBlock> {
        let host = self.lease.buffer.as_ref().ok_or("missing pinned buffer")?;
        match stream.clone_htod(host) {
            Ok(gpu) => Ok(PendingBlock {
                block: Some(self),
                gpu: Some(gpu),
                stream,
            }),
            Err(error) => {
                self.wait(&stream)?;
                Err(error.into())
            }
        }
    }

    fn wait(&mut self, stream: &CudaStream) -> Result<()> {
        if let Err(error) = stream.synchronize() {
            // Never recycle a buffer with an unknown DMA state.
            drop(self.lease.buffer.take());
            return Err(error.into());
        }
        Ok(())
    }

    fn builder(self, gpu: CudaSlice<bf16>, device: &Device) -> Result<VarBuilder<'static>> {
        let cuda = device.as_cuda_device()?;
        let len = gpu.len();
        let storage = Storage::Cuda(CudaStorage {
            slice: CudaStorageSlice::BF16(gpu),
            device: cuda.clone(),
        });
        let arena = Tensor::from_storage(storage, len, BackpropOp::none(), false);
        let group = &self.lease.pool.groups[self.index];
        let mut tensors = HashMap::with_capacity(group.tensors.len());
        for spec in &group.tensors {
            let item = arena
                .narrow(0, spec.offset_elements, spec.elements)?
                .reshape(spec.shape.as_slice())?;
            if tensors.insert(spec.name.clone(), item).is_some() {
                return Err("duplicate remapped packed tensor key".into());
            }
        }
        Ok(VarBuilder::from_tensors(tensors, DType::BF16, device))
    }
}

pub(crate) struct PendingBlock {
    block: Option<PackedBlock>,
    gpu: Option<CudaSlice<bf16>>,
    stream: Arc<CudaStream>,
}

impl PendingBlock {
    pub fn finish(mut self, device: &Device) -> Result<VarBuilder<'static>> {
        let mut block = self.block.take().ok_or("missing pending packed block")?;
        block.wait(&self.stream)?;
        let gpu = self.gpu.take().ok_or("missing pending GPU buffer")?;
        block.builder(gpu, device)
    }
}

impl Drop for PendingBlock {
    fn drop(&mut self) {
        if let Some(block) = &mut self.block {
            let _ = block.wait(&self.stream);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, io::Write};

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn cuda_packed_transfer_preserves_views_and_wakes_cancelled_reader() -> Result<()> {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-artifacts");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("packed-bf16-{}.safetensors", std::process::id()));
        let header = r#"{"model.diffusion_model.transformer_blocks.0.a":{"dtype":"BF16","shape":[128],"data_offsets":[0,256]},"model.diffusion_model.transformer_blocks.0.b":{"dtype":"BF16","shape":[128],"data_offsets":[256,512]}}"#;
        {
            let mut file = File::create_new(&path)?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(header.as_bytes())?;
            for val in [1_f32, -2.25] {
                let bits = bf16::from_f32(val).to_bits().to_le_bytes();
                for _ in 0..128 {
                    file.write_all(&bits)?;
                }
            }
        }
        let file = BlockFile::open(&path, 512)?;
        let device = Device::new_cuda(0)?;
        let pool = Pool::new(&device, file.packed_groups(1)?.unwrap())?.unwrap();
        let reader = pool.reader();
        let first = reader.read(&file, 0)?.unwrap();
        let second = reader.read(&file, 0)?.unwrap();
        std::thread::scope(|scope| {
            let pending = scope.spawn(|| reader.read(&file, 0).unwrap().is_none());
            reader.cancel();
            assert!(pending.join().unwrap());
        });
        drop(second);
        let packed = first.upload(&device)?;
        let plain = file.builder(Some(0), &device)?;
        for name in ["transformer_blocks.0.a", "transformer_blocks.0.b"] {
            assert_eq!(
                packed.get(128, name)?.to_vec1::<bf16>()?,
                plain.get(128, name)?.to_vec1::<bf16>()?,
            );
        }
        assert!(pool.reader().read(&file, 0)?.is_some());
        drop(file);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
