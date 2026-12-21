//! Materialize reviewed training windows only after checking rights records, splits
//! and actual nine-frame decoding. Re-encodes of a source share its scene group.
use crate::weights::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Window {
    video: PathBuf,
    scene: String,
    split: String,
    rights: String,
    source: String,
    caption: String,
    start_seconds: f64,
    sample_fps: u32,
}
fn assign(table: &mut HashMap<String, String>, key: &str, split: &str) -> Result<()> {
    if table
        .insert(key.to_owned(), split.to_owned())
        .is_some_and(|old| old != split)
    {
        return Err(format!("source/scene {key} appears in multiple splits").into());
    }
    Ok(())
}
pub fn prepare(args: &[String]) -> Result<()> {
    let [input, output] = args else {
        return Err("prepare-actions WINDOWS.json NEW_DIRECTORY".into());
    };
    let input = Path::new(input);
    let output = Path::new(output);
    if output.exists() || fs::metadata(input)?.len() > 1024 * 1024 {
        return Err("need fresh output and bounded manifest".into());
    }
    let windows: Vec<Window> = serde_json::from_slice(&fs::read(input)?)?;
    if windows.is_empty() || windows.len() > 4096 {
        return Err("expected 1..4096 reviewed windows".into());
    }
    let mut groups = HashMap::new();
    let mut hashes = HashMap::new();
    let mut sources = HashMap::new();
    let mut digests = HashMap::new();
    let mut splits: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
    for w in windows {
        if !matches!(w.split.as_str(), "train" | "validation" | "test")
            || [&w.rights, &w.scene, &w.source]
                .iter()
                .any(|s| s.trim().is_empty())
            || !(1..=24).contains(&w.sample_fps)
            || w.start_seconds < 0.
            || !w.start_seconds.is_finite()
        {
            return Err("invalid window, split or provenance".into());
        }
        aster_core::planner::validate_prompt(&w.caption)?;
        let path = std::path::absolute(input.parent().unwrap_or(Path::new(".")).join(&w.video))?;
        let digest = match digests.get(&path) {
            Some(v) => String::clone(v),
            None => {
                let mut h = Sha256::new();
                std::io::copy(&mut fs::File::open(&path)?, &mut h)?;
                let hash = format!("{:x}", h.finalize());
                digests.insert(path.clone(), hash.clone());
                hash
            }
        };
        assign(&mut groups, &w.scene, &w.split)?;
        assign(&mut hashes, &digest, &w.split)?;
        assign(&mut sources, &w.source, &w.split)?;
        crate::lora_train::frames(&path, w.start_seconds, w.sample_fps)?;
        let mut record = serde_json::to_value(&w)?;
        record["video"] = serde_json::to_value(path)?;
        record["sha256"] = digest.into();
        splits.entry(w.split).or_default().push(record);
    }
    if splits.len() != 3 {
        return Err("train, validation and test all need records".into());
    }
    let temp = output.with_extension(format!("prepare-{}", std::process::id()));
    fs::create_dir(&temp)?;
    let result = (|| -> Result<()> {
        for (name, records) in splits {
            fs::write(
                temp.join(format!("{name}.json")),
                serde_json::to_vec_pretty(&records)?,
            )?;
        }
        fs::rename(&temp, output)?;
        Ok(())
    })();
    if result.is_err() {
        for n in ["train", "validation", "test"] {
            let _ = fs::remove_file(temp.join(format!("{n}.json")));
        }
        let _ = fs::remove_dir(temp);
    }
    result
}
const EVENTS: [&str; 7] = [
    "hail",
    "stop",
    "approach_door",
    "open",
    "enter",
    "close",
    "depart",
];
const BOARDING_EVENTS: [&str; 4] = ["open", "enter", "close", "depart"];

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReviewScope {
    #[default]
    HailToDepart,
    Boarding,
}

impl ReviewScope {
    fn events(&self) -> &[&str] {
        match self {
            Self::HailToDepart => &EVENTS,
            Self::Boarding => &BOARDING_EVENTS,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    event: String,
    status: String,
    frame: Option<usize>,
    evidence: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Review {
    #[serde(default)]
    scope: ReviewScope,
    video: PathBuf,
    sha256: String,
    reviewer: String,
    observations: Vec<Observation>,
    appearance: String,
    geometry: String,
    motion: String,
    realism: String,
    artifacts: String,
}
fn score(observations: &[Observation], frames: usize, events: &[&str]) -> Result<(usize, bool)> {
    if observations.len() != events.len() {
        return Err(format!("expected {} observations", events.len()).into());
    }
    let mut confirmed = 0;
    let mut previous = None;
    let mut ordered = true;
    for (o, &name) in observations.iter().zip(events) {
        if o.event != name || o.evidence.trim().is_empty() {
            return Err("missing event or visual evidence".into());
        }
        match (o.status.as_str(), o.frame) {
            ("confirmed", Some(n)) if n < frames => {
                if previous.is_some_and(|p| n <= p) {
                    ordered = false;
                }
                previous = Some(n);
                confirmed += 1;
            }
            ("unconfirmed" | "contradicted", None) => {}
            _ => return Err(
                "confirmed events require a valid frame; other states have no confirmation frame"
                    .into(),
            ),
        }
    }
    Ok((confirmed, ordered && confirmed == events.len()))
}
pub fn review(args: &[String]) -> Result<()> {
    let [path] = args else {
        return Err("review-actions MANUAL_REVIEW.json".into());
    };
    let path = Path::new(path);
    if fs::metadata(path)?.len() > 1024 * 1024 {
        return Err("oversize review".into());
    }
    let r: Review = serde_json::from_slice(&fs::read(path)?)?;
    if [
        &r.reviewer,
        &r.appearance,
        &r.geometry,
        &r.motion,
        &r.realism,
        &r.artifacts,
    ]
    .iter()
    .any(|s| s.trim().is_empty())
    {
        return Err("missing reviewer or quality findings".into());
    }
    let video = path.parent().unwrap_or(Path::new(".")).join(&r.video);
    let mut h = Sha256::new();
    std::io::copy(&mut fs::File::open(&video)?, &mut h)?;
    if format!("{:x}", h.finalize()) != r.sha256 {
        return Err("review SHA-256 does not match video".into());
    }
    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(video)
        .output()?;
    if !probe.status.success() {
        return Err("video decode probe failed".into());
    }
    let frames = std::str::from_utf8(&probe.stdout)?.trim().parse()?;
    let events = r.scope.events();
    let (confirmed, complete) = score(&r.observations, frames, events)?;
    println!(
        "review=manual frames={frames} confirmed={confirmed} total={} complete_in_order={complete}",
        events.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_sequence_requires_ordered_distinct_evidence() {
        let mut observations = EVENTS
            .iter()
            .enumerate()
            .map(|(i, e)| Observation {
                event: e.to_string(),
                status: "confirmed".into(),
                frame: Some(i),
                evidence: "observed in reviewed frames".into(),
            })
            .collect::<Vec<_>>();
        assert_eq!(score(&observations, 10, &EVENTS).unwrap(), (7, true));
        assert_eq!(
            score(&observations[3..], 10, ReviewScope::Boarding.events()).unwrap(),
            (4, true)
        );
        observations[3].frame = Some(2);
        assert_eq!(score(&observations, 10, &EVENTS).unwrap(), (7, false));
        observations[3].status = "unconfirmed".into();
        observations[3].frame = None;
        assert_eq!(score(&observations, 10, &EVENTS).unwrap(), (6, false));
        observations[4].frame = Some(10);
        assert!(score(&observations, 10, &EVENTS).is_err());
    }
    #[test]
    fn rejects_shared_scene_or_digest_across_splits() {
        let mut assignments = HashMap::new();
        assert!(assign(&mut assignments, "same", "train").is_ok());
        assert!(assign(&mut assignments, "same", "train").is_ok());
        assert!(assign(&mut assignments, "same", "test").is_err());
    }
}
