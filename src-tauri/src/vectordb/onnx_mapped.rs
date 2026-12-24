//! Reads an ONNX model without its largest weight tables.
//!
//! The word table is ~80% of multilingual-e5-small. Loaded as plain bytes it is copied several
//! times and memory peaks at many times the file size. Here such a table is replaced with an
//! ONNX "external data" reference to its position in the same file, so ONNX Runtime maps it from
//! disk: only the rows in use occupy memory, and processes share them.

use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Smaller tensors stay inline; they are cheap and ONNX Runtime repacks them anyway.
const MIN_MAPPED_BYTES: u64 = 16 * 1024 * 1024;

// Protobuf field numbers from onnx.proto.
const MODEL_GRAPH: u64 = 7;
const GRAPH_INITIALIZER: u64 = 5;
const TENSOR_RAW_DATA: u64 = 9;
const TENSOR_EXTERNAL_DATA: u64 = 13;
const TENSOR_DATA_LOCATION: u64 = 14;
const LOCATION_EXTERNAL: u64 = 1;

enum Piece {
    Copy { start: u64, end: u64 },
    Bytes(Vec<u8>),
}

struct Field {
    number: u64,
    /// Start of the tag.
    start: u64,
    /// Start of the payload (after the length for length-delimited fields).
    body: u64,
    end: u64,
    is_message: bool,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn read_varint<R: Read>(r: &mut R, pos: &mut u64) -> io::Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let mut byte = [0u8; 1];
        r.read_exact(&mut byte)?;
        *pos += 1;
        value |= u64::from(byte[0] & 0x7f) << shift;
        if byte[0] < 0x80 {
            return Ok(value);
        }
    }
    Err(invalid("ONNX file: malformed number"))
}

/// List the fields between `start` and `end`, skipping over their payloads.
fn fields<R: Read + Seek>(r: &mut BufReader<R>, start: u64, end: u64) -> io::Result<Vec<Field>> {
    r.seek(SeekFrom::Start(start))?;
    let mut pos = start;
    let mut out = Vec::new();
    while pos < end {
        let field_start = pos;
        let tag = read_varint(r, &mut pos)?;
        let (body, len) = match tag & 7 {
            0 => {
                let body = pos;
                read_varint(r, &mut pos)?;
                (body, 0)
            }
            1 => (pos, 8),
            2 => {
                let len = read_varint(r, &mut pos)?;
                (pos, len)
            }
            5 => (pos, 4),
            _ => return Err(invalid("ONNX file: unknown field type")),
        };
        if len > end.saturating_sub(pos) {
            return Err(invalid("ONNX file: truncated field"));
        }
        r.seek_relative(len as i64)?;
        pos += len;
        out.push(Field { number: tag >> 3, start: field_start, body, end: pos, is_message: tag & 7 == 2 });
    }
    Ok(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_message(out: &mut Vec<u8>, number: u64, body: &[u8]) {
    put_varint(out, number << 3 | 2);
    put_varint(out, body.len() as u64);
    out.extend_from_slice(body);
}

fn message_header(number: u64, len: u64) -> Piece {
    let mut b = Vec::new();
    put_varint(&mut b, number << 3 | 2);
    put_varint(&mut b, len);
    Piece::Bytes(b)
}

fn total_len(pieces: &[Piece]) -> u64 {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Copy { start, end } => end - start,
            Piece::Bytes(b) => b.len() as u64,
        })
        .sum()
}

/// The tensor with its data replaced by a reference, or `None` if it should stay inline.
fn mapped_tensor<R: Read + Seek>(
    r: &mut BufReader<R>,
    tensor: &Field,
    location: &str,
    min_bytes: u64,
) -> io::Result<Option<Vec<Piece>>> {
    if tensor.end - tensor.body < min_bytes {
        return Ok(None);
    }
    let parts = fields(r, tensor.body, tensor.end)?;
    let Some(raw) = parts.iter().find(|f| f.number == TENSOR_RAW_DATA && f.is_message) else {
        return Ok(None);
    };
    // The mapped bytes are read in place as numbers of up to 8 bytes; f32 needs 4.
    if raw.end - raw.body < min_bytes || raw.body % 4 != 0 {
        return Ok(None);
    }
    let mut reference = Vec::new();
    for (key, value) in [
        ("location", location.to_string()),
        ("offset", raw.body.to_string()),
        ("length", (raw.end - raw.body).to_string()),
    ] {
        let mut entry = Vec::new();
        put_message(&mut entry, 1, key.as_bytes());
        put_message(&mut entry, 2, value.as_bytes());
        put_message(&mut reference, TENSOR_EXTERNAL_DATA, &entry);
    }
    put_varint(&mut reference, TENSOR_DATA_LOCATION << 3);
    put_varint(&mut reference, LOCATION_EXTERNAL);

    let mut body: Vec<Piece> = parts
        .iter()
        .filter(|f| f.number != TENSOR_RAW_DATA)
        .map(|f| Piece::Copy { start: f.start, end: f.end })
        .collect();
    body.push(Piece::Bytes(reference));
    let mut out = vec![message_header(GRAPH_INITIALIZER, total_len(&body))];
    out.append(&mut body);
    Ok(Some(out))
}

fn rewrite<R: Read + Seek>(source: R, len: u64, location: &str, min_bytes: u64) -> io::Result<Vec<u8>> {
    let mut r = BufReader::new(source);
    let mut pieces = Vec::new();
    for field in fields(&mut r, 0, len)? {
        if field.number != MODEL_GRAPH || !field.is_message {
            pieces.push(Piece::Copy { start: field.start, end: field.end });
            continue;
        }
        let mut graph = Vec::new();
        for part in fields(&mut r, field.body, field.end)? {
            let mapped = if part.number == GRAPH_INITIALIZER && part.is_message {
                mapped_tensor(&mut r, &part, location, min_bytes)?
            } else {
                None
            };
            match mapped {
                Some(mut tensor) => graph.append(&mut tensor),
                None => graph.push(Piece::Copy { start: part.start, end: part.end }),
            }
        }
        pieces.push(message_header(MODEL_GRAPH, total_len(&graph)));
        pieces.append(&mut graph);
    }

    let mut out = Vec::with_capacity(total_len(&pieces) as usize);
    for piece in pieces {
        match piece {
            Piece::Bytes(b) => out.extend_from_slice(&b),
            Piece::Copy { start, end } => {
                r.seek(SeekFrom::Start(start))?;
                let copied = (&mut r).take(end - start).read_to_end(&mut out)?;
                if copied as u64 != end - start {
                    return Err(invalid("ONNX file: unexpected end"));
                }
            }
        }
    }
    Ok(out)
}

/// Model bytes in which large tables point back into `model_path`. The session must be given the
/// folder of `model_path` as its external data folder.
pub fn read_with_mapped_tables(model_path: &Path) -> io::Result<Vec<u8>> {
    let name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("ONNX file: unusable file name"))?;
    let file = std::fs::File::open(model_path)?;
    let len = file.metadata()?.len();
    rewrite(file, len, name, MIN_MAPPED_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// ModelProto { ir_version, graph { node, initializer big, initializer small } , opset }
    fn model(table: &[u8], pad_name: &str) -> Vec<u8> {
        let tensor = |name: &str, data: &[u8]| {
            let mut t = vec![0x08, 0x02, 0x10, 0x01]; // dims, data_type
            put_message(&mut t, 8, name.as_bytes());
            put_message(&mut t, TENSOR_RAW_DATA, data);
            t
        };
        let mut graph = Vec::new();
        put_message(&mut graph, 1, b"node");
        put_message(&mut graph, GRAPH_INITIALIZER, &tensor(pad_name, table));
        put_message(&mut graph, GRAPH_INITIALIZER, &tensor("small", &[7; 8]));
        let mut m = vec![0x08, 0x06];
        put_message(&mut m, MODEL_GRAPH, &graph);
        put_message(&mut m, 8, b"opset");
        m
    }

    fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        hay.windows(needle.len()).position(|w| w == needle)
    }

    #[test]
    fn large_aligned_table_becomes_a_reference_and_the_rest_is_kept() {
        let table: Vec<u8> = (0..400u32).map(|i| (i % 251) as u8).collect();
        let mut seen_aligned = false;
        for name in ["t", "tt", "ttt", "tttt"] {
            let src = model(&table, name);
            let offset = find(&src, &table).unwrap();
            let out = rewrite(Cursor::new(&src), src.len() as u64, "model.onnx", 100).unwrap();
            if offset % 4 != 0 {
                assert_eq!(out, src, "unaligned table must stay inline");
                continue;
            }
            seen_aligned = true;
            assert!(find(&out, &table).is_none());
            assert!(find(&out, offset.to_string().as_bytes()).is_some());
            // The result must still be well-formed at every level.
            let mut r = BufReader::new(Cursor::new(&out));
            let top = fields(&mut r, 0, out.len() as u64).unwrap();
            assert_eq!(top.iter().map(|f| f.number).collect::<Vec<_>>(), [1, 7, 8]);
            let graph = fields(&mut r, top[1].body, top[1].end).unwrap();
            assert_eq!(graph.iter().map(|f| f.number).collect::<Vec<_>>(), [1, 5, 5]);
            let big = fields(&mut r, graph[1].body, graph[1].end).unwrap();
            assert_eq!(big.iter().map(|f| f.number).collect::<Vec<_>>(), [1, 2, 8, 13, 13, 13, 14]);
            let small = fields(&mut r, graph[2].body, graph[2].end).unwrap();
            assert_eq!(small.iter().map(|f| f.number).collect::<Vec<_>>(), [1, 2, 8, 9]);
        }
        assert!(seen_aligned);
    }

    #[test]
    fn truncated_file_is_an_error() {
        let src = model(&[1; 400], "t");
        let cut = src.len() - 20;
        assert!(rewrite(Cursor::new(&src[..cut]), cut as u64, "model.onnx", 100).is_err());
    }
}
