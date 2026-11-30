//! Opt-in CUDA regression using permissioned local media. The fixture contains
//! train.json, config.json and a resumed three-step adapter from the same inputs.
use std::{fs, path::Path, process::Command};
fn cli(root: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_aster"))
        .args(args)
        .current_dir(root)
        .env("ASTER_WEIGHT_MODE", "stream")
        .env("ASTER_T5_TRIM_PADDING", "1")
        .env("ASTER_PREFETCH", "1")
        .env("ASTER_PREFETCH_RAM_PERCENT", "3")
        .env("ASTER_PREFETCH_VRAM_PERCENT", "20")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "{log}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    log
}
fn hashes(p: &Path) -> Vec<String> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(p)
        .args(["-pix_fmt", "rgb24", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(o.status.success());
    String::from_utf8(o.stdout)
        .unwrap()
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(str::to_owned)
        .collect()
}
#[test]
#[ignore = "requires RTX CUDA worker, verified 2B weights, FFmpeg and ASTER_ATTENTION_FIXTURE"]
fn resumed_training_and_real_mp4() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_owned();
    let fixture = root.join(std::env::var("ASTER_ATTENTION_FIXTURE").unwrap());
    let out = fixture.join(format!("validation-{}", std::process::id()));
    fs::create_dir(&out).unwrap();
    let worker = "target/ltx/release/aster-ltx.exe";
    let path = out.join("continuous.safetensors");
    let text = cli(
        &root,
        &[
            "train-lora",
            "--worker",
            worker,
            "models/ltx-0.9.8-2b",
            fixture.join("train.json").to_str().unwrap(),
            path.to_str().unwrap(),
            "3",
            "--attention",
            fixture.join("config.json").to_str().unwrap(),
        ],
    );
    fs::write(out.join("training.log"), &text).unwrap();
    let peak = |key: &str| {
        text.match_indices(key)
            .map(|(i, _)| {
                text[i + key.len()..]
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
            })
            .max()
            .unwrap()
    };
    assert!((1..=12288).contains(&peak("gpu_sampled_peak_mib=")));
    assert!((1..64u64 << 30).contains(&peak("peak_process_bytes=Some(")));
    let resumed = fixture.join("resumed.safetensors");
    assert!(
        fs::read(&path).unwrap() == fs::read(&resumed).unwrap(),
        "checkpoint bytes differ: {} and {}",
        path.display(),
        resumed.display()
    );
    let mut frames = Vec::new();
    for mode in ["base", "zero", "adapted"] {
        let video = out.join(format!("{mode}.mp4"));
        let mut args = vec![
            "quality",
            "--prompt",
            "A single white swan glides slowly across a blue lake. Still camera.",
            "--output",
            video.to_str().unwrap(),
            "--worker",
            worker,
            "--profile",
            "corrected",
            "--seed",
            "95",
        ];
        if mode != "base" {
            args.extend([
                "--lora",
                path.to_str().unwrap(),
                "--lora-scale",
                if mode == "zero" { "0" } else { "1" },
            ]);
        }
        cli(&root, &args);
        frames.push(hashes(&video));
    }
    assert!(frames.iter().all(|f| f.len() == 25));
    assert_eq!(frames[0], frames[1]);
    assert_ne!(frames[0], frames[2]);
}
