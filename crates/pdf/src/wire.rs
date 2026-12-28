//! What goes between the program and its renderer through the pipes: a letter, a length and as many bytes.

use std::io::{Error, ErrorKind, Read, Result, Write};

/// Asked for: a PDF by its path or by its bytes, whose pages are counted, and the picture of a page.
pub const FILE: u8 = b'F';
pub const BYTES: u8 = b'B';
pub const PAGE: u8 = b'P';
/// Answered: the number of pages, a picture (width, height, and three bytes for each pixel), or why not.
pub const COUNT: u8 = b'N';
pub const PICTURE: u8 = b'I';
pub const FAILED: u8 = b'E';

pub struct Message {
	pub kind: u8,
	pub body: Vec<u8>,
}

/// Send the parts `body` as one message.
pub fn put(to: &mut impl Write, kind: u8, body: &[&[u8]]) -> Result<()> {
	let n: usize = body.iter().map(|b| b.len()).sum();
	to.write_all(&[kind])?;
	to.write_all(&(n as u64).to_le_bytes())?;
	body.iter().try_for_each(|b| to.write_all(b))?;
	to.flush()
}

/// The next message, of `most` bytes at most; none if the other side has ended.
pub fn get(from: &mut impl Read, most: u64) -> Result<Option<Message>> {
	let mut kind = [0];
	if from.read(&mut kind)? == 0 {
		return Ok(None);
	}
	let mut n = [0; 8];
	from.read_exact(&mut n)?;
	let n = u64::from_le_bytes(n);
	if n > most {
		return Err(Error::new(ErrorKind::InvalidData, "a message too long"));
	}
	let mut body = Vec::with_capacity(n as usize);
	if from.take(n).read_to_end(&mut body)? as u64 != n {
		return Err(ErrorKind::UnexpectedEof.into());
	}
	Ok(Some(Message {
		kind: kind[0],
		body,
	}))
}

/// The number `i` at the start of `body`.
pub fn number(body: &[u8], i: usize) -> Option<u32> {
	let b = body.get(i * 4..i * 4 + 4)?;
	Some(u32::from_le_bytes(b.try_into().ok()?))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn messages_arrive_whole() {
		let mut b = Vec::new();
		put(&mut b, PICTURE, &[&7u32.to_le_bytes(), &[1, 2, 3]]).unwrap();
		put(&mut b, FAILED, &[]).unwrap();
		let mut r = &b[..];
		let m = get(&mut r, 7).unwrap().unwrap();
		assert_eq!(
			(m.kind, number(&m.body, 0), number(&m.body, 1)),
			(PICTURE, Some(7), None)
		);
		assert_eq!(m.body[4..], [1, 2, 3]);
		let m = get(&mut r, 7).unwrap().unwrap();
		assert_eq!((m.kind, m.body.len()), (FAILED, 0));
		assert!(get(&mut r, 7).unwrap().is_none());
		assert!(get(&mut &b[..], 6).is_err() && get(&mut &b[..12], 7).is_err());
	}
}
