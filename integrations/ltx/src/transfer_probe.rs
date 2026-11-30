//! Measure real block compute with a real next-block DMA on a separate stream.
use crate::weights::Result;
use candle_core::{
    CpuStorage, Device, Storage, Tensor,
    cuda_backend::cudarc::driver::{
        CudaEvent,
        sys::{CUdevice_attribute, CUevent_flags},
    },
};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Serial,
    CopyFirst,
    ComputeFirst,
}

fn bf16_bytes(
    tensors: &HashMap<String, Tensor>,
    mut handle: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut entries: Vec<_> = tensors.iter().collect();
    entries.sort_unstable_by_key(|(name, _)| *name);
    for (_, tensor) in entries {
        let (storage, layout) = tensor.storage_and_layout();
        let Storage::Cpu(CpuStorage::BF16(values)) = &*storage else {
            return Err("transfer probe requires CPU BF16 weights".into());
        };
        if !layout.is_contiguous()
            || layout.start_offset() != 0
            || values.len() != tensor.elem_count()
        {
            return Err("transfer probe requires whole contiguous tensors".into());
        }
        // SAFETY: a fully initialized BF16 slice has a two-byte transparent
        // representation. Its byte view is read-only and cannot outlive storage.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values.as_slice()))
        };
        handle(bytes)?;
    }
    Ok(())
}

pub(crate) fn run(
    tensors: HashMap<String, Tensor>,
    device: &Device,
    compute: impl Fn() -> candle_core::Result<Tensor>,
) -> Result<()> {
    const MIB: usize = 1024 * 1024;
    let bytes = tensors
        .values()
        .try_fold(0usize, |total, tensor| {
            total
                .checked_add(tensor.elem_count().checked_mul(2)?)
                .filter(|n| *n <= 256 * MIB)
        })
        .ok_or("transfer probe block exceeds 256 MiB")?;
    if bytes == 0 || crate::prefetch::free_vram(device)? < 4096 * MIB + bytes {
        return Err("insufficient CUDA headroom for transfer probe".into());
    }
    let compute_stream = device.as_cuda_device()?.cuda_stream();
    let copy_stream = compute_stream.context().new_stream()?;
    let async_engines = compute_stream
        .context()
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)?;
    println!("profile_h2d_context async_engines={async_engines}");
    let staging_start = Instant::now();
    // SAFETY: the entire byte slice is initialized below before any DMA or read.
    let mut host = unsafe { copy_stream.context().alloc_pinned::<u8>(bytes)? };
    let mut expected = Sha256::new();
    let host_ptr = host.as_mut_ptr()?;
    let mut offset = 0;
    bf16_bytes(&tensors, |payload| {
        if payload.len() > bytes - offset {
            return Err("invalid transfer probe payload size".into());
        }
        // SAFETY: the destination lies inside the pinned allocation and the
        // source is a separate CPU tensor. No GPU work has been submitted yet.
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), host_ptr.add(offset), payload.len())
        };
        offset += payload.len();
        expected.update(payload);
        Ok(())
    })?;
    if offset != bytes {
        return Err("incomplete transfer probe payload".into());
    }
    let expected = expected.finalize();
    let staging_us = staging_start.elapsed().as_micros();
    drop(tensors);
    // SAFETY: every run writes all bytes before reading the buffer.
    let mut gpu = unsafe { copy_stream.alloc::<u8>(bytes)? };
    let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let mut run = |schedule: Schedule| -> Result<(Tensor, [f32; 6], u128)> {
        let epoch = compute_stream.record_event(flags)?;
        copy_stream.wait(&epoch)?;
        let mut submit_copy = || -> Result<(CudaEvent, CudaEvent, u128)> {
            let start = copy_stream.record_event(flags)?;
            let submit = Instant::now();
            copy_stream.memcpy_htod(&host, &mut gpu)?;
            let submit_us = submit.elapsed().as_micros();
            Ok((start, copy_stream.record_event(flags)?, submit_us))
        };
        let uploaded_before = (schedule != Schedule::ComputeFirst)
            .then(&mut submit_copy)
            .transpose()?;
        if let Some((_, copy_end, _)) = &uploaded_before
            && schedule == Schedule::Serial
        {
            compute_stream.wait(copy_end)?;
        }
        let compute_start = compute_stream.record_event(flags)?;
        let output = compute()?;
        let compute_end = compute_stream.record_event(flags)?;
        let (copy_start, copy_end, submit_us) = match uploaded_before {
            Some(events) => events,
            None => submit_copy()?,
        };
        compute_end.synchronize()?;
        copy_end.synchronize()?;
        let relative = |event: &CudaEvent| epoch.elapsed_ms(event);
        let x0 = relative(&copy_start)?;
        let x1 = relative(&copy_end)?;
        let y0 = relative(&compute_start)?;
        let y1 = relative(&compute_end)?;
        Ok((
            output,
            [
                x1 - x0,
                y1 - y0,
                (x1.min(y1) - x0.max(y0)).max(0.),
                x1.max(y1),
                x0,
                y0,
            ],
            submit_us,
        ))
    };
    use Schedule::{ComputeFirst, CopyFirst, Serial};
    let reference = run(Serial)?.0;
    run(CopyFirst)?;
    run(ComputeFirst)?;
    for (index, schedules) in [
        [Serial, CopyFirst, ComputeFirst],
        [ComputeFirst, Serial, CopyFirst],
        [CopyFirst, ComputeFirst, Serial],
    ]
    .into_iter()
    .enumerate()
    {
        for schedule in schedules {
            let (
                output,
                [
                    copy_ms,
                    compute_ms,
                    intersection_ms,
                    total_ms,
                    copy_start_ms,
                    compute_start_ms,
                ],
                submit_us,
            ) = run(schedule)?;
            let error = (&output - &reference)?
                .abs()?
                .max_all()?
                .to_dtype(candle_core::DType::F32)?
                .to_scalar::<f32>()?;
            if error != 0.0 {
                return Err(
                    format!("transfer probe computed different block output: {error}").into(),
                );
            }
            println!(
                "profile_h2d round={} schedule={schedule:?} bytes={bytes} pinned_staging_us={staging_us} copy_ms={copy_ms:.4} compute_ms={compute_ms:.4} intersection_ms={intersection_ms:.4} total_ms={total_ms:.4} copy_start_ms={copy_start_ms:.4} compute_start_ms={compute_start_ms:.4} copy_submit_us={submit_us} output_max_abs_error={error}",
                index + 1
            );
        }
    }
    let returned = copy_stream.clone_dtoh(&gpu)?;
    if Sha256::digest(&returned) != expected {
        return Err("next-block payload changed during CUDA transfer".into());
    }
    println!("profile_h2d_verified bytes={bytes} dma_sha256={expected:x}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn packs_bf16_in_name_order_and_rejects_tensor_views() -> Result<()> {
        let cpu = &Device::Cpu;
        let a = Tensor::full(1_f32, (2,), cpu)?.to_dtype(DType::BF16)?;
        let b = Tensor::full(2_f32, (1,), cpu)?.to_dtype(DType::BF16)?;
        let tensors = HashMap::from([("b".into(), b), ("a".into(), a.clone())]);
        let mut bytes = Vec::new();
        bf16_bytes(&tensors, |part| {
            bytes.extend_from_slice(part);
            Ok(())
        })?;
        assert_eq!(
            bytes,
            [0x3f80u16, 0x3f80, 0x4000]
                .into_iter()
                .flat_map(u16::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        let view = a.narrow(0, 1, 1)?;
        let tensors = HashMap::from([("view".into(), view)]);
        assert!(bf16_bytes(&tensors, |_| Ok(())).is_err());
        Ok(())
    }
}
