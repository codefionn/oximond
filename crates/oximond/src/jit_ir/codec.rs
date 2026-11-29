//! The serde encoding of trace profiles and compile dumps, over either bincode
//! release: `bincode-2` (the default) or `bincode-1`.
//!
//! bincode 2's `standard` configuration writes the bytes bincode 1's
//! `DefaultOptions` writes (variable-width integers, little endian), and its
//! `legacy` configuration the bytes of bincode 1's `serialize` (fixed-width
//! integers). A file written under one feature reads under the other.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::io;

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

/// Encodes `value` with fixed-width integers.
///
/// # Errors
///
/// A value serde cannot encode.
pub fn encode_fixed<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    #[cfg(feature = "bincode-2")]
    return bincode::serde::encode_to_vec(value, bincode::config::legacy()).map_err(invalid);
    #[cfg(not(feature = "bincode-2"))]
    bincode::serialize(value).map_err(invalid)
}

/// Decodes what [`encode_fixed`] wrote. Bytes past the value are ignored.
///
/// # Errors
///
/// Bytes that do not decode to a `T`.
pub fn decode_fixed<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    #[cfg(feature = "bincode-2")]
    return bincode::serde::decode_from_slice(bytes, bincode::config::legacy())
        .map(|(value, _)| value)
        .map_err(invalid);
    #[cfg(not(feature = "bincode-2"))]
    bincode::deserialize(bytes).map_err(invalid)
}

/// Encodes `value` with variable-width integers, in at most `LIMIT` bytes.
///
/// # Errors
///
/// A value serde cannot encode, or one longer than `LIMIT` bytes.
pub fn encode_varint<T: Serialize, const LIMIT: usize>(value: &T) -> io::Result<Vec<u8>> {
    #[cfg(feature = "bincode-2")]
    {
        let bytes =
            bincode::serde::encode_to_vec(value, bincode::config::standard()).map_err(invalid)?;
        if bytes.len() > LIMIT {
            return Err(invalid(format!(
                "the encoding takes {} bytes, past the limit of {LIMIT}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }
    #[cfg(not(feature = "bincode-2"))]
    {
        use bincode::Options;
        bincode::DefaultOptions::new()
            .with_limit(LIMIT as u64)
            .serialize(value)
            .map_err(invalid)
    }
}

/// Decodes what [`encode_varint`] wrote, all of `bytes`. `LIMIT` bounds what
/// the length prefixes in `bytes` may claim; callers bound `bytes` itself.
///
/// # Errors
///
/// Bytes that do not decode to a `T`, a length prefix past `LIMIT`, or bytes
/// left over after the value.
pub fn decode_varint<T: DeserializeOwned, const LIMIT: usize>(bytes: &[u8]) -> io::Result<T> {
    #[cfg(feature = "bincode-2")]
    {
        let config = bincode::config::standard().with_limit::<LIMIT>();
        let (value, read) = bincode::serde::decode_from_slice(bytes, config).map_err(invalid)?;
        if read != bytes.len() {
            return Err(invalid(format!(
                "{} bytes left over after the value",
                bytes.len() - read
            )));
        }
        Ok(value)
    }
    #[cfg(not(feature = "bincode-2"))]
    {
        use bincode::Options;
        bincode::DefaultOptions::new()
            .with_limit(LIMIT as u64)
            .reject_trailing_bytes()
            .deserialize(bytes)
            .map_err(invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_fixed, decode_varint, encode_fixed, encode_varint};
    use serde::{Deserialize, Serialize};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum Shape {
        Unit,
        Pair(u16, i32),
        Named { flag: bool, value: f64 },
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Sample {
        small: u8,
        wide: u64,
        negative: i64,
        length: usize,
        text: String,
        list: Vec<u32>,
        missing: Option<i8>,
        present: Option<char>,
        shapes: Vec<Shape>,
    }

    fn sample() -> Sample {
        Sample {
            small: 7,
            wide: 300_000,
            negative: -129,
            length: 251,
            text: "ox".to_owned(),
            list: vec![1, 250, 65_536],
            missing: None,
            present: Some('λ'),
            shapes: vec![
                Shape::Unit,
                Shape::Pair(9, -2),
                Shape::Named {
                    flag: true,
                    value: 0.5,
                },
            ],
        }
    }

    // Bytes bincode 1.3 writes for `sample()`, so either feature is checked
    // against the files the other one writes.
    const FIXED: &[u8] = &[
        7, 224, 147, 4, 0, 0, 0, 0, 0, 127, 255, 255, 255, 255, 255, 255, 255, 251, 0, 0, 0, 0, 0,
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 111, 120, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 250, 0, 0, 0,
        0, 0, 1, 0, 0, 1, 206, 187, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 9, 0, 254, 255,
        255, 255, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 224, 63,
    ];
    const VARINT: &[u8] = &[
        7, 252, 224, 147, 4, 0, 251, 1, 1, 251, 251, 0, 2, 111, 120, 3, 1, 250, 252, 0, 0, 1, 0, 0,
        1, 206, 187, 3, 0, 1, 9, 3, 2, 1, 0, 0, 0, 0, 0, 0, 224, 63,
    ];

    #[test]
    fn both_bincode_releases_write_the_same_bytes() {
        let fixed = encode_fixed(&sample()).unwrap();
        let varint = encode_varint::<_, 1024>(&sample()).unwrap();
        assert_eq!(fixed, FIXED);
        assert_eq!(varint, VARINT);
        assert_eq!(decode_fixed::<Sample>(FIXED).unwrap(), sample());
        assert_eq!(decode_varint::<Sample, 1024>(VARINT).unwrap(), sample());
    }

    #[test]
    fn the_varint_codec_holds_its_limit_and_rejects_trailing_bytes() {
        assert!(encode_varint::<_, 8>(&sample()).is_err());
        let mut longer = VARINT.to_vec();
        longer.push(0);
        assert!(decode_varint::<Sample, 1024>(&longer).is_err());
        assert_eq!(
            decode_fixed::<Sample>(&[FIXED, &[0]].concat()).unwrap(),
            sample()
        );
    }
}
