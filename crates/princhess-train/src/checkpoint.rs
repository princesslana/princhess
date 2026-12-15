use std::fs::{self, File};
use std::io::{self, BufWriter, ErrorKind, IntoInnerError, Write};
use std::path::Path;
use std::str;

use toml::{Table, Value};

const BLOCK_LENGTHS_KEY: &str = "block_lengths";

pub struct Checkpoint {
    pub header: Table,
    pub blocks: Vec<Vec<f32>>,
}

#[must_use]
pub fn is_checkpoint_file(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "checkpoint")
}

/// Writes a TOML header followed by raw f32 blocks, crash-safely: the data is
/// written to a temporary file and fsynced before being renamed over `path`, so
/// an OS crash at any point leaves either the previous or the new checkpoint.
///
/// # Errors
///
/// Returns any I/O error from writing, syncing or renaming.
pub fn save(path: &Path, header: &Table, blocks: &[&[f32]]) -> io::Result<()> {
    let mut header = header.clone();
    let lengths = blocks
        .iter()
        .map(|b| Value::Integer(b.len() as i64))
        .collect();
    header.insert(BLOCK_LENGTHS_KEY.into(), Value::Array(lengths));
    let header_text = header.to_string();

    let tmp_path = path.with_extension("tmp");
    let mut out = BufWriter::new(File::create(&tmp_path)?);
    out.write_all(&(header_text.len() as u64).to_le_bytes())?;
    out.write_all(header_text.as_bytes())?;
    for block in blocks {
        out.write_all(bytemuck::cast_slice(block))?;
    }
    out.into_inner()
        .map_err(IntoInnerError::into_error)?
        .sync_all()?;

    fs::rename(&tmp_path, path)?;

    // The rename itself is only durable once the directory entry is synced.
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    File::open(dir)?.sync_all()
}

/// # Errors
///
/// Returns an I/O error if the file cannot be read or is not a complete checkpoint.
pub fn load(path: &Path) -> io::Result<Checkpoint> {
    let bytes = fs::read(path)?;
    let invalid = |msg: &str| io::Error::new(ErrorKind::InvalidData, msg.to_string());

    let header_len = bytes
        .first_chunk::<8>()
        .map(|b| u64::from_le_bytes(*b) as usize)
        .ok_or_else(|| invalid("truncated header"))?;
    let header_end = 8usize.saturating_add(header_len);
    let header_text = bytes
        .get(8..header_end)
        .ok_or_else(|| invalid("truncated header"))?;
    let mut header = str::from_utf8(header_text)
        .map_err(|_| invalid("header is not UTF-8"))?
        .parse::<Table>()
        .map_err(|e| invalid(&format!("bad header: {e}")))?;

    let lengths: Vec<usize> = match header.remove(BLOCK_LENGTHS_KEY) {
        Some(Value::Array(lengths)) => lengths
            .iter()
            .map(|v| v.as_integer().map(|n| n as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("bad block lengths"))?,
        _ => return Err(invalid("missing block lengths")),
    };

    let expected_len = header_end + lengths.iter().sum::<usize>() * size_of::<f32>();
    if bytes.len() != expected_len {
        return Err(invalid(&format!(
            "size {} does not match expected {expected_len}",
            bytes.len()
        )));
    }

    let mut offset = header_end;
    let blocks = lengths
        .iter()
        .map(|&len| {
            let end = offset + len * size_of::<f32>();
            let block = bytemuck::pod_collect_to_vec(&bytes[offset..end]);
            offset = end;
            block
        })
        .collect();

    Ok(Checkpoint { header, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::{env, process};

    #[test]
    fn test_round_trip() {
        let dir = env::temp_dir().join(format!("princhess-ckpt-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.checkpoint");

        let mut header = Table::new();
        header.insert("step".into(), Value::Integer(42));
        let a = [1.0f32, -2.5, 3.25];
        let b = [0.5f32; 5];

        save(&path, &header, &[&a, &b]).unwrap();
        // Overwriting must work too.
        save(&path, &header, &[&a, &b]).unwrap();
        let ckpt = load(&path).unwrap();

        assert!(is_checkpoint_file(&path));
        assert_eq!(ckpt.header.get("step"), Some(&Value::Integer(42)));
        assert_eq!(ckpt.blocks, vec![a.to_vec(), b.to_vec()]);
        assert!(!path.with_extension("tmp").exists());

        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        assert!(load(&path).is_err());

        fs::remove_dir_all(&dir).unwrap();
    }
}
