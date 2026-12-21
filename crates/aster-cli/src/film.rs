//! Reproducible image-to-video presets. The worker still owns all model execution.
use aster_core::{
    mp4,
    video::VideoSpec,
    wind::{NeuralMotion, WindScene},
};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SR: &str = "models/realesrgan/realesr-general-x4v3.pth";
const DEPTH: &str = "models/teachers/depth-v2-small/depth_anything_v2_vits.pth";

struct Job {
    output: PathBuf,
    dir: PathBuf,
    ffmpeg: PathBuf,
    worker: String,
    image: PathBuf,
    prompt: String,
    profile: &'static str,
    seed: u64,
    segments: usize,
    frames: usize,
    wind: Option<bool>,
    dev: bool,
}
impl Job {
    fn parse(args: &[String]) -> Result<Self> {
        let mut opts = std::collections::HashMap::new();
        for pair in args.chunks(2) {
            if pair.len() != 2 || opts.insert(pair[0].as_str(), pair[1].as_str()).is_some() {
                return Err(format!("missing value or duplicate option {}", pair[0]).into());
            }
        }
        let flag = if opts.contains_key("--prompt-file") {
            "--prompt-file"
        } else {
            "--prompt"
        };
        let prompt = crate::prompt_argument(&[
            flag.into(),
            opts.remove(flag)
                .ok_or("provide --prompt or --prompt-file")?
                .into(),
        ])?;
        let image = PathBuf::from(opts.remove("--image").ok_or("missing --image")?);
        let output = PathBuf::from(opts.remove("--output").ok_or("missing --output")?);
        let seed = opts.remove("--seed").unwrap_or("44").parse::<u64>()?;
        let wind = match opts.remove("--motion").unwrap_or("natural") {
            "natural" => None,
            "wind-left" => Some(true),
            "wind-right" => Some(false),
            _ => return Err("--motion natural|wind-left|wind-right".into()),
        };
        let model = opts.remove("--model").unwrap_or("2b");
        let seconds = opts.remove("--seconds").unwrap_or(match (model, wind) {
            ("13b", _) => "2",
            (_, Some(_)) => "6",
            _ => "3",
        });
        let (profile, segments, frames) = match (model, seconds) {
            ("2b", "3" | "6") => (
                "reference960-3s-fullvae",
                if seconds == "6" { 2 } else { 1 },
                72,
            ),
            ("13b", "2") if wind.is_none() => ("reference13b-multiscale-2s", 1, 48),
            _ => return Err("film supports 2b 3/6s or 13b 2s natural".into()),
        };
        seed.checked_add(segments as u64 - 1)
            .ok_or("seed overflow")?;
        let worker = opts
            .remove("--worker")
            .unwrap_or(if cfg!(windows) {
                "target/ltx/release/aster-ltx.exe"
            } else {
                "target/ltx/release/aster-ltx"
            })
            .to_owned();
        let ffmpeg = crate::resolve_ffmpeg(opts.remove("--ffmpeg").map(PathBuf::from))?;
        if let Some(flag) = opts.keys().next() {
            return Err(format!("unexpected film option {flag}").into());
        }
        let dir = output.with_extension("film");
        if output.extension().and_then(|e| e.to_str()) != Some("mp4")
            || output.try_exists()?
            || dir.try_exists()?
        {
            return Err(
                "use a fresh --output name ending in .mp4 (also reserves .film folder)".into(),
            );
        }
        for path in [
            image.as_path(),
            Path::new(&worker),
            ffmpeg.as_path(),
            Path::new(if wind.is_some() { DEPTH } else { SR }),
        ] {
            if !path.is_file() {
                return Err(format!("missing file {}", path.display()).into());
            }
        }
        Ok(Self {
            dir,
            image,
            output,
            prompt,
            profile,
            segments,
            frames,
            seed,
            wind,
            dev: model == "13b",
            worker,
            ffmpeg,
        })
    }

    fn worker(&self, cmd: &mut Command, stage: &str) -> Result<()> {
        let log = self.dir.join(format!("{stage}.log"));
        let file = File::create_new(&log)?;
        eprintln!("[film] {stage} -> {}", log.display());
        let t = Instant::now();
        let status = cmd.stdout(file.try_clone()?).stderr(file).status()?;
        if !status.success() {
            let message = fs::read_to_string(&log).unwrap_or_default();
            let last = message
                .lines()
                .rev()
                .find(|line| !line.is_empty())
                .unwrap_or("");
            return Err(format!("failed {stage} ({status}), {last}\nSee {}", log.display()).into());
        }
        eprintln!("[film] {stage} {:.1}s", t.elapsed().as_secs_f64());
        Ok(())
    }

    fn ff(&self) -> Command {
        let mut c = Command::new(&self.ffmpeg);
        c.args(["-v", "error", "-nostdin", "-n"]);
        c
    }

    fn png(&self, rgb: &[u8], size: &str, filter: &str, path: &Path) -> Result<()> {
        let mut process = self
            .ff()
            .args([
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                size,
                "-i",
                "pipe:0",
                "-frames:v",
                "1",
                "-vf",
                filter,
                "-update",
                "1",
            ])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()?;
        let sent = process.stdin.take().ok_or("missing pipe")?.write_all(rgb);
        let status = process.wait()?;
        sent?;
        if !status.success() {
            return Err("could not encode reference frame".into());
        }
        Ok(())
    }

    fn prepare_wind(&self, from_right: bool) -> Result<WindScene> {
        let data = self
            .ff()
            .arg("-i")
            .arg(&self.image)
            .args([
                "-frames:v",
                "1",
                "-vf",
                "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()?;
        if !data.status.success() || data.stdout.len() != 1920 * 1080 * 3 {
            return Err("cannot prepare source RGB".into());
        }
        let mut maps = vec![];
        for x in [0, 420, 840] {
            let image = self.dir.join(format!("crop{x}.png"));
            let map = image.with_extension("safetensors");
            self.png(
                &data.stdout,
                "1920x1080",
                &format!("crop=1080:1080:{x}:0"),
                &image,
            )?;
            self.worker(
                crate::checked_worker(&self.worker)?
                    .args(["depth-frame", DEPTH])
                    .arg(image)
                    .arg(&map),
                &format!("depth{x}"),
            )?;
            maps.push(fs::read(map)?);
        }
        let scene = WindScene::new(&data.stdout, [&maps[0], &maps[1], &maps[2]], from_right)?;
        eprintln!("[film] foreground centers {:?}", scene.centers());
        fs::write(
            self.dir.join("centers.txt"),
            format!("{:?}", scene.centers()),
        )?;
        Ok(scene)
    }

    fn guides(&self, s: &WindScene, part: usize) -> Result<(PathBuf, PathBuf)> {
        let times = if part == 0 {
            [0, 20, 31, 45, 62, 71]
        } else {
            [0, 15, 30, 42, 55, 71]
        };
        let mut keys = vec![];
        for frame in times {
            let name = format!("guide-{part}-{frame}.png");
            let f = s.render(part * self.frames + frame)?;
            self.png(
                &f.rgb,
                "1920x1080",
                "scale=960:544:flags=lanczos",
                &self.dir.join(&name),
            )?;
            if frame > 0 {
                keys.push(format!(r#"{{"frame":{frame},"image":"{name}"}}"#))
            }
        }
        let file = self.dir.join(format!("keyframes-{part}.json"));
        fs::write(&file, format!("[{}]", keys.join(",")))?;
        Ok((self.dir.join(format!("guide-{part}-0.png")), file))
    }

    fn native(&self) -> (usize, usize) {
        if self.dev { (896, 448) } else { (960, 544) }
    }
    fn generate(&self, part: usize, scene: Option<&WindScene>, image: &Path) -> Result<PathBuf> {
        let mp4 = self.dir.join(format!("ltx-{part}.mp4"));
        let rgb = mp4.with_extension("rgb");
        let mut c = crate::checked_worker(&self.worker)?;
        let bit = |enable: bool| if enable { "1" } else { "0" };
        c.env("ASTER_WEIGHT_MODE", "stream")
            .env("ASTER_PREFETCH", "1")
            .env(
                "ASTER_PREFETCH_RAM_PERCENT",
                if self.dev { "65" } else { "3" },
            )
            .env(
                "ASTER_PREFETCH_VRAM_PERCENT",
                if self.dev { "22" } else { "40" },
            )
            .env("ASTER_PREFETCH_EXACT_SLOTS", bit(!self.dev))
            .env("ASTER_ATTENTION_QUERY_CHUNK", "512")
            .env("ASTER_T5_TRIM_PADDING", bit(!self.dev))
            .env("ASTER_REUSE_CAPTION", bit(!self.dev))
            .env("ASTER_PROFILE_STAGES", "1")
            .env("ASTER_EXPERIMENT_STG_PREFIX", bit(self.dev))
            .env("ASTER_EXPERIMENT_LAYERWISE_GUIDANCE", bit(self.dev))
            .env("ASTER_EXPERIMENT_PACKED_BLOCK_WEIGHTS", bit(self.dev))
            .env("ASTER_EXPERIMENT_PACKED_OVERLAP", bit(self.dev))
            .args([
                "quality",
                "--prompt",
                &self.prompt,
                "--models",
                "models/ltx-0.9.8-2b",
                "--output",
            ])
            .arg(&mp4)
            .arg("--ffmpeg")
            .arg(&self.ffmpeg)
            .args(["--profile", self.profile, "--seed"])
            .arg((self.seed + part as u64).to_string())
            .args(["--quality", "high", "--native-rgb"])
            .arg(&rgb);
        if let Some(s) = scene {
            let (first, manifest) = self.guides(s, part)?;
            c.arg("--image").arg(first).arg("--keyframes").arg(manifest);
        } else {
            c.arg("--image").arg(image);
        }
        self.worker(&mut c, &format!("ltx-{part}"))?;
        let (w, h) = self.native();
        if fs::metadata(&rgb)?.len() != (w * h * 3 * self.frames) as u64 {
            return Err("unexpected model frame count".into());
        }
        Ok(rgb)
    }

    fn finish(&self, paths: &[PathBuf], scene: Option<&WindScene>) -> Result<()> {
        let (w, h) = self.native();
        let (width, height) = if scene.is_some() {
            (1920, 1080)
        } else {
            (w * 2, h * 2)
        };
        let spec = VideoSpec {
            width,
            height,
            frames: self.frames * self.segments,
            fps_num: 24,
            fps_den: 1,
        };
        let options = mp4::ExportOptions::new(Some(1920), Some(1080), mp4::Quality::High)?;
        let mut changed = 0u64;
        let mut motion = NeuralMotion::default();
        mp4::encode_with_options(&self.ffmpeg, &self.output, spec, options, |out| {
            let mut bytes = vec![
                0;
                if scene.is_some() {
                    w * h * 3
                } else {
                    out.frame_bytes()
                }
            ];
            for (part, path) in paths.iter().enumerate() {
                let mut file = File::open(path)?;
                for i in 0..self.frames {
                    let index = part * self.frames + i;
                    file.read_exact(&mut bytes)?;
                    if let Some(scene) = scene {
                        let (rgb, count) = motion.apply(scene.render(index)?, &bytes)?;
                        changed += count as u64;
                        out.write_frame(index, &rgb)?;
                    } else {
                        out.write_frame(index, &bytes)?
                    }
                }
                if file.read(&mut [0u8])? != 0 {
                    return Err(io::Error::other("unexpected extra RGB data"));
                }
            }
            Ok(())
        })?;
        if scene.is_some() {
            let report = format!(
                "pixels_modified_by_ltx_before_encoding={changed} total={}\n",
                spec.frames * width * height
            );
            eprint!("{report}");
            fs::write(self.dir.join("motion.txt"), report)?;
        }
        Ok(())
    }
}

pub fn run(args: &[String]) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let job = Job::parse(args)?;
    let t = Instant::now();
    fs::create_dir(&job.dir)?;
    fs::write(job.dir.join("prompt.txt"), &job.prompt)?;
    fs::write(
        job.dir.join("job.txt"),
        format!(
            "profile={} seed={} image={:?} wind_from_right={:?} frames={} fps=24 output=1920x1080 crf=16 sr_percent={}\n",
            job.profile,
            job.seed,
            job.image,
            job.wind,
            job.frames * job.segments,
            if job.wind.is_some() { 0 } else { 58 }
        ),
    )?;
    let scene = job.wind.map(|side| job.prepare_wind(side)).transpose()?;
    let mut image = job.image.clone();
    let mut outputs = vec![];
    let mut temps = vec![];
    let (w, h) = job.native();
    for part in 0..job.segments {
        let rgb = job.generate(part, scene.as_ref(), &image)?;
        if scene.is_none() {
            if part + 1 < job.segments {
                let mut f = File::open(&rgb)?;
                let mut buf = vec![0; w * h * 3];
                f.seek(SeekFrom::End(-(buf.len() as i64)))?;
                f.read_exact(&mut buf)?;
                image = job.dir.join(format!("next-{part}.png"));
                job.png(&buf, &format!("{w}x{h}"), "null", &image)?;
            }
            let detail = job.dir.join(format!("detail-{part}.rgb"));
            job.worker(
                crate::checked_worker(&job.worker)?
                    .args(["restore-frames", SR])
                    .arg(&rgb)
                    .arg(w.to_string())
                    .arg(h.to_string())
                    .arg("58")
                    .arg(&detail),
                &format!("restore-{part}"),
            )?;
            outputs.push(detail);
            temps.push(rgb);
        } else {
            outputs.push(rgb)
        }
    }
    eprintln!("[film] composing and encoding Full HD");
    job.finish(&outputs, scene.as_ref())?;
    for path in temps.into_iter().chain(outputs) {
        fs::remove_file(path)?
    }
    let done = format!(
        "output={} elapsed_s={:.3} cli_peak_bytes={:?}",
        job.output.display(),
        t.elapsed().as_secs_f64(),
        aster_core::memory::peak_working_set_bytes()?
    );
    fs::write(job.dir.join("timing.txt"), &done)?;
    println!("{done}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(extra: &[&str]) -> String {
        let args = ["--image", "a.png", "--prompt", "Wind", "--output", "a.mp4"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        Job::parse(&args).err().unwrap().to_string()
    }
    #[test]
    fn rejects_incompatible_jobs_before_allocating_gpu_memory() {
        assert!(check(&["--model", "13b", "--motion", "wind-left"]).contains("supports"));
        assert!(check(&["--seconds", "5"]).contains("supports"));
        assert!(check(&["--motion", "spin"]).contains("--motion"));
        assert!(check(&["--image", "b.png"]).contains("duplicate"));
        assert!(check(&["--seconds", "6", "--seed", "18446744073709551615"]).contains("overflow"));
    }

    #[test]
    #[ignore = "requires ASTER_TEST_FFMPEG; exercises RGB transport, not inference"]
    fn natural_export_accepts_both_restored_rgb_sizes() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("film-rgb-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let mut job = Job {
            dir: dir.clone(),
            output: dir.join("test.mp4"),
            ffmpeg: std::env::var("ASTER_TEST_FFMPEG")?.into(),
            worker: String::new(),
            image: PathBuf::new(),
            prompt: String::new(),
            profile: "",
            seed: 0,
            segments: 1,
            frames: 1,
            wind: None,
            dev: false,
        };
        for (dev, w, h) in [(false, 1920, 1088), (true, 1792, 896)] {
            job.dev = dev;
            let path = dir.join("input.rgb");
            File::create_new(&path)?.set_len(w * h * 3)?;
            job.finish(std::slice::from_ref(&path), None)?;
            assert!(fs::metadata(&job.output)?.len() > 0);
            fs::remove_file(path)?;
            fs::remove_file(&job.output)?;
        }
        fs::remove_dir(dir)?;
        Ok(())
    }
}
