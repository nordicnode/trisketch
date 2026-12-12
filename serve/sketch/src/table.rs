//! INT8 static token table loader.
//! Binary format (little-endian): magic "TSK1", u32 vocab, u32 dim,
//! vocab f32 row scales, vocab*dim i8 row-major. tokens.txt: row-ordered.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

pub struct Table {
    pub dim: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
    pub index: HashMap<String, u32>,
    pub word_cache: std::sync::RwLock<HashMap<String, Vec<u32>>>,
}

impl Table {
    pub fn load(dir: &Path) -> std::io::Result<Self> {
        let mut bin = Vec::new();
        fs::File::open(dir.join("potion_int8.bin"))?.read_to_end(&mut bin)?;
        if &bin[0..4] != b"TSK1" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad magic in potion_int8.bin",
            ));
        }
        let vocab = u32::from_le_bytes(bin[4..8].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bin[8..12].try_into().unwrap()) as usize;
        let soff = 12;
        let mut scales = vec![0f32; vocab];
        for i in 0..vocab {
            let o = soff + i * 4;
            scales[i] = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
        }
        let doff = soff + vocab * 4;
        let data: Vec<i8> = bin[doff..doff + vocab * dim]
            .iter()
            .map(|b| *b as i8)
            .collect();
        let tok_text = fs::read_to_string(dir.join("potion_tokens.txt"))?;
        let mut index = HashMap::with_capacity(vocab);
        for (i, line) in tok_text.lines().enumerate() {
            index.insert(line.to_string(), i as u32);
        }
        Ok(Table {
            dim,
            scales,
            data,
            index,
            word_cache: std::sync::RwLock::new(HashMap::new()),
        })
    }

    #[inline]
    pub fn row(&self, id: u32) -> (f32, &[i8]) {
        let id = id as usize;
        (self.scales[id], &self.data[id * self.dim..(id + 1) * self.dim])
    }

    #[inline]
    pub fn lookup(&self, tok: &str) -> Option<u32> {
        self.index.get(tok).copied()
    }
}
