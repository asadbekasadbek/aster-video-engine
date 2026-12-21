use crate::weights::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3_vl::{Config, Qwen3VLModel};
use serde::Deserialize;
use std::{fs, path::Path};
use tokenizers::Tokenizer;

fn pack_image(rgb: &image::RgbImage) -> Vec<f32> {
    let (w, h) = rgb.dimensions();
    let mut pixels = Vec::new();
    for by in (0..h).step_by(32) {
        for bx in (0..w).step_by(32) {
            for py in [0, 16] {
                for px in [0, 16] {
                    for c in 0..3 {
                        for _ in 0..2 {
                            for y in 0..16 {
                                for x in 0..16 {
                                    pixels.push(
                                        f32::from(rgb.get_pixel(bx + px + x, by + py + y)[c])
                                            / 127.5
                                            - 1.,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    pixels
}

pub fn run(args: &[String]) -> Result<()> {
    let (args, cuda) = match args {
        [rest @ .., flag] if flag == "--cuda" => (rest, true),
        _ => (args, false),
    };
    let [model_dir, photo] = args else {
        return Err("qwen-caption MODEL_DIRECTORY FRAME [--cuda]".into());
    };
    let caption = infer(
        Path::new(model_dir),
        &image::open(photo)?.into_rgb8(),
        "Describe the main subject and its surroundings in one short sentence.",
        cuda,
        8,
        40,
    )?;
    println!("{caption}");
    Ok(())
}

#[derive(Deserialize)]
struct Detection {
    bbox_2d: [u16; 4],
}

fn grounding_box(response: &str) -> Result<[u16; 4]> {
    let text = response.trim();
    let json = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```"))
        .and_then(|body| body.trim().strip_suffix("```"))
        .unwrap_or(text);
    let entries: Vec<Detection> = serde_json::from_str(json)?;
    let [target] = entries.as_slice() else {
        return Err("the text must select one visible object".into());
    };
    let [left, top, right, bottom] = target.bbox_2d;
    if left >= right || top >= bottom || right > 1000 || bottom > 1000 {
        return Err("invalid normalized grounding box".into());
    }
    Ok(target.bbox_2d)
}

pub(crate) fn locate(dir: &Path, first: &image::RgbImage, query: &str) -> Result<[u16; 4]> {
    if query.trim().is_empty() || query.len() > 512 || query.chars().any(char::is_control) {
        return Err("object description must be a nonempty single line up to 512 bytes".into());
    }
    let request = format!(
        "Locate exactly one object matching this description: {query}\nReturn only a JSON array with one object containing bbox_2d and the literal label 'target'. The bbox_2d is [x_min,y_min,x_max,y_max] with coordinates normalized to 0-1000. Use [] if no single object matches."
    );
    let response = infer(dir, first, &request, true, 16, 96)?;
    grounding_box(&response)
        .map_err(|error| format!("Qwen grounding failed: {error}; response={response:?}").into())
}

fn infer(
    dir: &Path,
    rgb: &image::RgbImage,
    question: &str,
    cuda: bool,
    longest_blocks: u32,
    max_response_tokens: usize,
) -> Result<String> {
    let (device, dtype) = if cuda {
        if !cfg!(feature = "teacher-cuda") {
            return Err("rebuild with --features teacher-cuda".into());
        }
        let status = std::process::Command::new("nvidia-smi")
            .args([
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ])
            .output()?;
        if !status.status.success()
            || std::str::from_utf8(&status.stdout)?.trim().parse::<u64>()? < 10752
        {
            return Err(
                "Qwen BF16 requires at least 10752 MiB free on GPU 0 for this configuration".into(),
            );
        }
        (Device::new_cuda(0)?, DType::BF16)
    } else {
        (Device::Cpu, DType::F32)
    };
    let mut config: Config = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let positions = if longest_blocks > 8 { 1024 } else { 256 };
    config.text_config.max_position_embeddings = positions;
    let shards = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    .map(|s| dir.join(s));
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    // Safety: the two completed local checkpoint files must remain immutable during inference.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shards, dtype, &device)? };
    eprintln!("qwen: loading {dtype:?} model");
    let model = Qwen3VLModel::new(&config, vb)?;
    let longest = rgb.width().max(rgb.height()) as f32;
    let extent = |n: u32| ((n as f32 / longest * longest_blocks as f32).round() as u32).max(1) * 32;
    let (w, h) = (extent(rgb.width()), extent(rgb.height()));
    let rgb = image::imageops::resize(rgb, w, h, image::imageops::FilterType::CatmullRom);
    let pixels = pack_image(&rgb);
    let rows = (w * h / 256) as usize;
    let grid = Tensor::new(&[[1u32, h / 16, w / 16]], &device)?;
    let vision = Tensor::from_vec(pixels, (rows, 1536), &device)?.to_dtype(dtype)?;
    let encode = |s: &str| {
        tokenizer
            .encode(s, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| e.to_string())
    };
    let prefix = encode("<|im_start|>user\n<|vision_start|>")?;
    let suffix = encode(&format!(
        "<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n"
    ))?;
    if prefix.len() + rows / 4 + suffix.len() + max_response_tokens > positions {
        return Err("Qwen request exceeds the configured position budget".into());
    }
    let mut pos = 0;
    let token_step = |id: u32, pos: usize| -> candle_core::Result<Tensor> {
        model.forward(
            &Tensor::new(&[[id]], &device)?,
            None,
            None,
            None,
            None,
            vec![1],
            vec![vec![]],
            vec![vec![]],
            &[pos],
        )
    };
    eprintln!("qwen: processing prompt and image");
    for id in prefix {
        token_step(id, pos)?;
        pos += 1;
    }
    let n = rows / 4;
    let pad = Tensor::from_vec(vec![151655u32; n], (1, n), &device)?;
    model.forward(
        &pad,
        Some(vision),
        None,
        Some(grid),
        None,
        vec![n],
        vec![vec![(0, n)]],
        vec![vec![]],
        &[pos],
    )?;
    pos += n;
    let mut logits = None;
    for id in suffix {
        logits = Some(token_step(id, pos)?);
        pos += 1;
    }
    let mut logits = logits.ok_or("empty assistant prefix")?;
    let mut ids = Vec::new();
    eprintln!("qwen: decoding response");
    for step in 0..max_response_tokens {
        let id = logits.flatten_all()?.argmax(0)?.to_scalar::<u32>()?;
        if matches!(id, 151643 | 151645) {
            break;
        }
        ids.push(id);
        if (step + 1) % 8 == 0 {
            eprintln!("qwen: decoded {} tokens", step + 1);
        }
        logits = token_step(id, pos)?;
        pos += 1;
    }
    if ids.is_empty() {
        return Err("empty Qwen response".into());
    }
    Ok(tokenizer.decode(&ids, true).map_err(|e| e.to_string())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grounding_requires_one_ordered_box_with_normalized_coordinates() -> Result<()> {
        assert_eq!(
            grounding_box("```json\n[{\"bbox_2d\":[12,30,522,960],\"label\":\"twig\"}]\n```")?,
            [12, 30, 522, 960]
        );
        for bad in [
            "[]",
            "[{\"bbox_2d\":[12,30,522,1001]}]",
            "[{\"bbox_2d\":[12,30,12,31]}]",
            "[{\"bbox_2d\":[1,2,3,4]},{\"bbox_2d\":[4,5,6,7]}]",
        ] {
            assert!(grounding_box(bad).is_err());
        }
        Ok(())
    }
    #[test]
    fn groups_four_patches_before_advancing_to_next_merged_column() {
        let rgb = image::RgbImage::from_fn(64, 32, |x, y| image::Rgb([x as u8, y as u8, 255]));
        let values = pack_image(&rgb);
        let unscale = |v: f32| ((v + 1.) * 127.5).round() as u8;
        assert_eq!(values.len(), 8 * 1536);
        assert_eq!(unscale(values[1536]), 16);
        assert_eq!(unscale(values[2 * 1536 + 512]), 16);
        assert_eq!(unscale(values[4 * 1536]), 32);
        assert_eq!(values[15], values[256 + 15]);
    }
}
