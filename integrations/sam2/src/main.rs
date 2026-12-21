use candle_core::{Device, Tensor};
use sam2_rs::{BoxPrompt, Sam2InteractiveVideoPredictor, Sam2Variant, VideoPredictorConfig};
use std::{
    collections::BTreeSet,
    fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (checkpoint, folder, initial, count, out, mode) = match args.as_slice() {
        [checkpoint, folder, mask, count, out] => (checkpoint, folder, mask, count, out, "legacy"),
        [mode, checkpoint, folder, initial, count, out]
            if matches!(mode.as_str(), "track-box" | "track-mask" | "track-boxes") => {
            (checkpoint, folder, initial, count, out, mode.as_str())
        }
        _ => return Err("use aster-sam2 track-box|track-boxes|track-mask CHECKPOINT PNG_DIRECTORY SEED FRAME_COUNT NEW_DIRECTORY, or supply a first ID mask with JPEG_DIRECTORY".into()),
    };
    let png_frames = mode != "legacy";
    let count: usize = count.parse()?;
    if !(2..=128).contains(&count) {
        return Err("frame count must be 2..128".into());
    }
    let mut paths = Vec::new();
    for e in fs::read_dir(folder)? {
        let p = e?.path();
        if p.extension()
            .is_some_and(|s| s == if png_frames { "png" } else { "jpg" })
        {
            paths.push(p);
        }
    }
    paths.sort();
    if paths.len() < count {
        return Err("insufficient frames".into());
    }
    paths.truncate(count);
    let frames = paths
        .iter()
        .map(|p| Ok(image::open(p)?.into_rgb8()))
        .collect::<Result<Vec<_>>>()?;
    let refs = frames
        .iter()
        .map(|f| {
            (
                f.as_raw().as_slice(),
                f.width() as usize,
                f.height() as usize,
            )
        })
        .collect::<Vec<_>>();
    let (_, w, h) = refs[0];
    if refs.iter().any(|(_, a, b)| (*a, *b) != (w, h)) {
        return Err("frame size changed".into());
    }
    if Path::new(out).exists() {
        return Err("output directory exists".into());
    }
    let boxes = match mode {
        "track-box" => vec![(1, parse_box(initial, w, h)?)],
        "track-boxes" => parse_boxes(initial, w, h)?,
        _ => Vec::new(),
    };
    let net = Sam2InteractiveVideoPredictor::load_sam2_1(
        Sam2Variant::HieraTiny,
        checkpoint,
        VideoPredictorConfig::default(),
    )?;
    let mut session = net.init_state(&refs)?;
    if !boxes.is_empty() {
        for &(id, prompt) in &boxes {
            net.add_new_points_or_box(&mut session, 0, id, &[], Some(prompt), true)?;
        }
    } else {
        let labels = initial_labels(initial, w, h)?;
        let ids = labels
            .iter()
            .copied()
            .filter(|v| !matches!(v, 0 | 255))
            .collect::<BTreeSet<_>>();
        if ids.is_empty() {
            return Err("no objects in initial mask".into());
        }
        for id in ids {
            let mask = Tensor::from_vec(
                labels.iter().map(|p| f32::from(*p == id)).collect(),
                (h, w),
                &Device::Cpu,
            )?;
            net.add_new_mask(&mut session, 0, u32::from(id), &mask)?;
        }
    }
    let outputs = net.propagate_in_video(&mut session, None, None, false)?;
    if outputs.len() != count {
        return Err("incomplete propagation".into());
    }
    fs::create_dir(out)?;
    let mut tracks = if mode == "track-boxes" {
        for &(id, _) in &boxes {
            fs::create_dir(Path::new(out).join(format!("object-{id}")))?;
        }
        let mut report = BufWriter::new(fs::File::create_new(Path::new(out).join("tracks.csv"))?);
        writeln!(
            report,
            "frame,id,visible_pixels,x0,y0,x1,y1,center_x,center_y"
        )?;
        Some(report)
    } else {
        None
    };
    for result in outputs {
        let n = result.object_ids.len();
        let scores = result.masks.reshape((n, h * w))?.to_vec2::<f32>()?;
        let frame = result.frame_index;
        let name = paths
            .get(frame)
            .and_then(|p| p.file_name())
            .ok_or("invalid tracked frame")?;
        if let Some(report) = &mut tracks {
            if n != boxes.len() || boxes.iter().any(|(id, _)| !result.object_ids.contains(id)) {
                return Err("tracked object IDs differ from the seeds".into());
            }
            for (row, id) in scores.iter().zip(result.object_ids) {
                let mask = row
                    .iter()
                    .map(|&score| {
                        if score.is_finite() {
                            Ok(if score > 0. { 255 } else { 0 })
                        } else {
                            Err("nonfinite mask score")
                        }
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let path = Path::new(out).join(format!("object-{id}")).join(name);
                image::save_buffer(path, &mask, w as u32, h as u32, image::ColorType::L8)?;
                write_stats(report, &mask, w, frame, id)?;
            }
            continue;
        }
        let mut mask = vec![0u8; h * w];
        let mut best = vec![0f32; h * w];
        for (row, id) in scores.iter().zip(result.object_ids) {
            for (j, &score) in row.iter().enumerate() {
                if !score.is_finite() {
                    return Err("nonfinite mask score".into());
                }
                if score > best[j] {
                    best[j] = score;
                    mask[j] = if png_frames { 255 } else { u8::try_from(id)? };
                }
            }
        }
        let mut output = Path::new(out).join(name);
        output.set_extension("png");
        image::save_buffer(output, &mask, w as u32, h as u32, image::ColorType::L8)?;
    }
    if let Some(mut report) = tracks {
        report.flush()?;
    }
    println!("sam2_tracked_frames={count}");
    Ok(())
}

fn parse_boxes(text: &str, width: usize, height: usize) -> Result<Vec<(u32, BoxPrompt)>> {
    let mut boxes = Vec::new();
    let mut ids = BTreeSet::new();
    for seed in text.split(';') {
        let (id, value) = seed.split_once(':').ok_or("seed must be ID:x0,y0,x1,y1")?;
        let id: u32 = id.parse()?;
        if boxes.len() >= 8 || !(1..255).contains(&id) || !ids.insert(id) {
            return Err("supply at most eight distinct object IDs in 1..254".into());
        }
        boxes.push((id, parse_box(value, width, height)?));
    }
    Ok(boxes)
}

fn write_stats(
    report: &mut impl Write,
    mask: &[u8],
    width: usize,
    frame: usize,
    id: u32,
) -> std::io::Result<()> {
    let mut min = [usize::MAX; 2];
    let mut max = [0; 2];
    let mut sum = [0_f64; 2];
    let mut count = 0_usize;
    for (i, _) in mask.iter().enumerate().filter(|(_, p)| **p != 0) {
        count += 1;
        for (axis, coordinate) in [i % width, i / width].into_iter().enumerate() {
            min[axis] = min[axis].min(coordinate);
            max[axis] = max[axis].max(coordinate + 1);
            sum[axis] += coordinate as f64;
        }
    }
    if count == 0 {
        writeln!(report, "{frame},{id},0,,,,,,")
    } else {
        writeln!(
            report,
            "{frame},{id},{count},{},{},{},{},{:.3},{:.3}",
            min[0],
            min[1],
            max[0],
            max[1],
            sum[0] / count as f64,
            sum[1] / count as f64
        )
    }
}

fn parse_box(text: &str, width: usize, height: usize) -> Result<BoxPrompt> {
    let values = text
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let [x0, y0, x1, y1] = values.as_slice() else {
        return Err("box must contain four pixel coordinates".into());
    };
    if x0 >= x1 || y0 >= y1 || *x1 > width || *y1 > height {
        return Err("box lies outside the first video frame".into());
    }
    Ok(BoxPrompt {
        x0: *x0 as f32,
        y0: *y0 as f32,
        x1: *x1 as f32,
        y1: *y1 as f32,
    })
}

fn initial_labels(path: &str, w: usize, h: usize) -> Result<Vec<u8>> {
    let mut r = png::Decoder::new(BufReader::new(fs::File::open(path)?)).read_info()?;
    let i = r.info();
    if (i.width as usize, i.height as usize) != (w, h)
        || i.bit_depth != png::BitDepth::Eight
        || !matches!(
            i.color_type,
            png::ColorType::Grayscale | png::ColorType::Indexed
        )
    {
        return Err("invalid first-frame ID mask".into());
    }
    let mut labels = vec![0; w * h];
    r.next_frame(&mut labels)?;
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_object_seed_and_occluded_track() -> Result<()> {
        assert_eq!(parse_boxes("1:0,0,5,5;3:3,3,6,6", 8, 8)?[1].0, 3);
        assert!(parse_boxes("1:0,0,5,5;1:2,2,6,6", 8, 8).is_err());
        assert!(parse_boxes("1:0,0,9,5", 8, 8).is_err());
        let mut csv = Vec::new();
        write_stats(&mut csv, &[0, 255, 255, 0], 2, 0, 1)?;
        write_stats(&mut csv, &[0; 4], 2, 1, 1)?;
        assert_eq!(
            std::str::from_utf8(&csv)?,
            "0,1,2,0,0,2,2,0.500,0.500\n1,1,0,,,,,,\n"
        );
        Ok(())
    }
}
