use std::{
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

pub struct Monitor {
    stop: mpsc::Sender<()>,
    handle: Option<thread::JoinHandle<()>>,
    stage: Arc<AtomicU8>,
}

pub enum GpuStage {
    Other = 0,
    Denoise = 1,
    VaeDecode = 2,
}

impl Monitor {
    pub fn start() -> Self {
        let (stop, receive) = mpsc::channel();
        let stage = Arc::new(AtomicU8::new(GpuStage::Other as u8));
        let observed_stage = Arc::clone(&stage);
        let handle = thread::spawn(move || {
            let start = Instant::now();
            let mut baseline = None;
            let mut peak = 0_u64;
            let mut samples = 0_u64;
            let mut utilization = 0_f64;
            let mut failures = 0_u64;
            let mut stage_peaks = [0_u64; 3];
            loop {
                let phase = observed_stage.load(Ordering::Relaxed);
                let mut command = Command::new("nvidia-smi");
                command.args([
                    "--id=0",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ]);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    command.creation_flags(0x08000000);
                }
                let observation = command
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        let text = String::from_utf8(o.stdout).ok()?;
                        let (memory, utilization) = text.trim().split_once(',')?;
                        Some((
                            memory.trim().parse::<u64>().ok()?,
                            utilization.trim().parse::<f64>().ok()?,
                        ))
                    });
                if let Some((memory, busy)) = observation {
                    baseline.get_or_insert(memory);
                    peak = peak.max(memory);
                    samples += 1;
                    utilization += busy;
                    if phase == observed_stage.load(Ordering::Relaxed) {
                        let peak = &mut stage_peaks[usize::from(phase)];
                        *peak = (*peak).max(memory);
                    }
                } else {
                    failures += 1;
                }
                if receive.recv_timeout(Duration::from_millis(200))
                    != Err(mpsc::RecvTimeoutError::Timeout)
                {
                    break;
                }
            }
            if let Some(baseline) = baseline {
                println!(
                    "telemetry_scope=device_wide gpu_baseline_mib={baseline} gpu_sampled_peak_mib={peak} gpu_samples={samples} gpu_sample_errors={failures} gpu_mean_utilization_percent={} gpu_sampling_wait_ms=200 telemetry_elapsed_ms={} energy=unavailable",
                    utilization / samples as f64,
                    start.elapsed().as_millis()
                );
                if stage_peaks[1] != 0 && stage_peaks[2] != 0 {
                    println!(
                        "gpu_stage_sampled_peak_mib denoise={} vae_decoder={}",
                        stage_peaks[1], stage_peaks[2]
                    );
                }
            } else {
                println!("gpu_peak_vram=unavailable gpu_sample_errors={failures}");
            }
        });
        Self {
            stop,
            handle: Some(handle),
            stage,
        }
    }

    pub fn set_stage(&self, stage: GpuStage) {
        self.stage.store(stage as u8, Ordering::Relaxed);
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Stage wall time. Synchronization is opt-in so normal inference does not pay
/// for profiling barriers. Nested block intervals are part of denoising time.
pub fn profiling() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ASTER_PROFILE_STAGES").as_deref() == Ok("1"))
}

pub fn weight_io_profiling() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ASTER_PROFILE_WEIGHT_IO").as_deref() == Ok("1"))
}

pub fn stage(
    device: &candle_core::Device,
    start: &mut Instant,
    name: &str,
) -> candle_core::Result<()> {
    if profiling() {
        device.synchronize()?;
        println!(
            "profile_stage={name} elapsed_ms={}",
            start.elapsed().as_millis()
        );
        *start = Instant::now();
    }
    Ok(())
}
