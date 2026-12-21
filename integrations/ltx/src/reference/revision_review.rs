//! RGB comparison and feathered composition before video encoding.
use crate::weights::Result;
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Mask {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    feather: usize,
}

impl Mask {
    pub(crate) fn parse(text: &str, [width, height]: [usize; 2]) -> Result<Self> {
        let values = text
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<usize>, _>>()?;
        let [left, top, w, h, feather] = values.as_slice() else {
            return Err("mask must be x,y,width,height,feather in pixels".into());
        };
        let right = left.checked_add(*w).filter(|&x| x <= width);
        let bottom = top.checked_add(*h).filter(|&y| y <= height);
        match (right, bottom) {
            (Some(right), Some(bottom)) if *feather > 0 && *feather < (*w.min(h)).div_ceil(2) => {
                Ok(Self {
                    left: *left,
                    top: *top,
                    right,
                    bottom,
                    feather: *feather,
                })
            }
            _ => Err("mask extent or feather is invalid".into()),
        }
    }

    fn alpha(self, x: usize, y: usize) -> u8 {
        if !(self.left..self.right).contains(&x) || !(self.top..self.bottom).contains(&y) {
            return 0;
        }
        let distance = (x - self.left)
            .min(self.right - 1 - x)
            .min(y - self.top)
            .min(self.bottom - 1 - y);
        let t = distance.min(self.feather) as f64 / self.feather as f64;
        (255.0 * t * t * (3.0 - 2.0 * t)).round() as u8
    }

    pub(crate) fn raster(self, width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .map(|index| self.alpha(index % width, index / width))
            .collect()
    }
}

#[derive(Default)]
struct Changes {
    latent_outside: u64,
    masked_outside: u64,
    masked_inside: u64,
    masked_transition: u64,
    latent_outside_max: u8,
}

fn blend(old: [u8; 3], new: [u8; 3], alpha: u8) -> [u8; 3] {
    if alpha == 0 {
        return old;
    }
    if alpha == 255 {
        return new;
    }
    let alpha = u32::from(alpha);
    std::array::from_fn(|channel| {
        let mixed = u32::from(old[channel]) * (255 - alpha) + u32::from(new[channel]) * alpha;
        ((mixed + 127) / 255) as u8
    })
}

pub(crate) fn compose_rgb(original: &[u8], edited: &mut [u8], alpha: &[u8]) -> std::io::Result<()> {
    if original.len() != edited.len() || edited.len() != 3 * alpha.len() {
        return Err(std::io::Error::other(
            "RGB mask and image dimensions differ",
        ));
    }
    for ((old, new), &alpha) in original
        .as_chunks::<3>()
        .0
        .iter()
        .zip(edited.as_chunks_mut::<3>().0)
        .zip(alpha)
    {
        *new = blend(*old, *new, alpha);
    }
    Ok(())
}

fn compose(
    original: &[[u8; 3]],
    edited: &[[u8; 3]],
    alpha: &[u8],
    output: &mut [[u8; 3]],
) -> Changes {
    let mut changes = Changes::default();
    for (((old, new), &alpha), pixel) in original.iter().zip(edited).zip(alpha).zip(output) {
        *pixel = blend(*old, *new, alpha);
        if alpha == 0 {
            changes.masked_outside += u64::from(pixel != old);
            changes.latent_outside += u64::from(new != old);
            for channel in 0..3 {
                changes.latent_outside_max = changes
                    .latent_outside_max
                    .max(new[channel].abs_diff(old[channel]));
            }
        } else {
            changes.masked_inside += u64::from(pixel != old);
            changes.masked_transition += u64::from(pixel != old && alpha < 255);
        }
    }
    changes
}

// Measure the largest edit introduced at the first active pixel beside
// the unchanged exterior. Visual review still checks the whole feather band.
fn outer_edge_delta(original: &[[u8; 3]], output: &[[u8; 3]], alpha: &[u8], width: usize) -> u8 {
    let mut max_delta = 0;
    for (i, &a) in alpha.iter().enumerate() {
        if a == 0 {
            continue;
        }
        let boundary = (i >= width && alpha[i - width] == 0)
            || alpha.get(i + width) == Some(&0)
            || (!i.is_multiple_of(width) && alpha[i - 1] == 0)
            || (!(i + 1).is_multiple_of(width) && alpha[i + 1] == 0);
        if boundary {
            for channel in 0..3 {
                max_delta = max_delta.max(original[i][channel].abs_diff(output[i][channel]));
            }
        }
    }
    max_delta
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [original, edited, width, height, rectangle, out] = args else {
        return Err(
            "use review-revision ORIGINAL.rgb EDITED.rgb WIDTH HEIGHT X,Y,W,H,FEATHER NEW_DIR"
                .into(),
        );
    };
    let [width, height] = [width.parse::<usize>()?, height.parse::<usize>()?];
    if !(1..=2048).contains(&width) || !(1..=2048).contains(&height) {
        return Err("review frame dimensions must be within 1..=2048".into());
    }
    let mask = Mask::parse(rectangle, [width, height])?;
    let pixels = width * height;
    let frame_bytes = 3 * pixels;
    let original = File::open(original)?;
    let edited = File::open(edited)?;
    let (source_meta, edit_meta) = (original.metadata()?, edited.metadata()?);
    let size = source_meta.len();
    let frames = size / frame_bytes as u64;
    if !source_meta.is_file()
        || !edit_meta.is_file()
        || size != edit_meta.len()
        || !size.is_multiple_of(frame_bytes as u64)
        || !(1..=121).contains(&frames)
    {
        return Err("RGB inputs must have matching dimensions and 1..=121 whole frames".into());
    }
    let mut source = BufReader::new(original);
    let mut edit = BufReader::new(edited);
    let out = Path::new(out);
    fs::create_dir(out)?;
    let mut masked = BufWriter::new(File::create_new(out.join("masked.rgb"))?);
    let mut report = BufWriter::new(File::create_new(out.join("frames.csv"))?);
    writeln!(
        report,
        "frame,latent_changed_outside,masked_changed_outside,masked_changed_inside,masked_changed_feather,latent_outside_max_channel_delta,masked_outer_edge_max_channel_delta"
    )?;
    let alpha = mask.raster(width, height);
    image::save_buffer(
        out.join("mask.png"),
        &alpha,
        width as u32,
        height as u32,
        image::ColorType::L8,
    )?;
    let exterior = alpha.iter().filter(|&&a| a == 0).count() as u64 * frames;
    let (mut before, mut after, mut result) = (
        vec![0; frame_bytes],
        vec![0; frame_bytes],
        vec![0; frame_bytes],
    );
    let mut total = Changes::default();
    let mut max_edge = 0;
    for frame in 0..frames {
        source.read_exact(&mut before)?;
        edit.read_exact(&mut after)?;
        let old = before.as_chunks::<3>().0;
        let changes = compose(
            old,
            after.as_chunks::<3>().0,
            &alpha,
            result.as_chunks_mut::<3>().0,
        );
        let edge = outer_edge_delta(old, result.as_chunks::<3>().0, &alpha, width);
        max_edge = max_edge.max(edge);
        total.latent_outside += changes.latent_outside;
        total.masked_outside += changes.masked_outside;
        total.masked_inside += changes.masked_inside;
        total.masked_transition += changes.masked_transition;
        total.latent_outside_max = total.latent_outside_max.max(changes.latent_outside_max);
        writeln!(
            report,
            "{frame},{},{},{},{},{},{edge}",
            changes.latent_outside,
            changes.masked_outside,
            changes.masked_inside,
            changes.masked_transition,
            changes.latent_outside_max
        )?;
        masked.write_all(&result)?;
    }
    masked.flush()?;
    report.flush()?;
    println!(
        "scope=rgb24_before_encoding width={width} height={height} frames={frames} exterior_pixels={exterior} latent_changed_exterior={} latent_max_exterior_delta={} masked_changed_exterior={} masked_changed_interior={} masked_changed_feather={} masked_outer_edge_max_delta={max_edge}",
        total.latent_outside,
        total.latent_outside_max,
        total.masked_outside,
        total.masked_inside,
        total.masked_transition
    );
    if total.masked_outside != 0 || total.masked_inside == 0 {
        return Err("no localized edit was verified".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feather_preserves_exterior_and_keeps_center() -> Result<()> {
        let mask = Mask::parse("1,1,7,7,2", [9, 9])?;
        assert!(Mask::parse("1,1,9,7,2", [9, 9]).is_err());
        assert!(Mask::parse("1,1,7,7,0", [9, 9]).is_err());
        let alpha: Vec<_> = (0..81).map(|i| mask.alpha(i % 9, i / 9)).collect();
        let original = [[12, 64, 250]; 81];
        let edited = [[44, 96, 200]; 81];
        let mut out = [[0; 3]; 81];
        let changes = compose(&original, &edited, &alpha, &mut out);
        assert_eq!(changes.masked_outside, 0);
        assert_eq!(changes.masked_inside, 25);
        assert_eq!(out[0], original[0]);
        assert_eq!(out[2 * 9 + 2], [28, 80, 225]);
        assert_eq!(out[4 * 9 + 4], edited[0]);
        assert_eq!(outer_edge_delta(&original, &out, &alpha, 9), 25);
        let mut inline = edited;
        compose_rgb(original.as_flattened(), inline.as_flattened_mut(), &alpha)?;
        assert_eq!(inline, out);
        assert!(compose_rgb(&[0; 1], &mut [0; 1], &alpha).is_err());
        Ok(())
    }
}
