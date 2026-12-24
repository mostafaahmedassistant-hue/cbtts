//! Minimal safetensors reader (F32 tensors only).
use std::collections::HashMap;

enum J { S(String), N(f64), A(Vec<J>), O(Vec<(String, J)>) }

struct P<'a> { b: &'a [u8], i: usize }
impl<'a> P<'a> {
    fn ws(&mut self) { while self.i < self.b.len() && (self.b[self.i] as char).is_whitespace() { self.i += 1; } }
    fn val(&mut self) -> J {
        self.ws();
        match self.b[self.i] {
            b'{' => {
                self.i += 1;
                let mut o = vec![];
                loop {
                    self.ws();
                    if self.b[self.i] == b'}' { self.i += 1; break; }
                    let k = match self.val() { J::S(s) => s, _ => panic!("bad key") };
                    self.ws();
                    assert_eq!(self.b[self.i], b':');
                    self.i += 1;
                    let v = self.val();
                    o.push((k, v));
                    self.ws();
                    if self.b[self.i] == b',' { self.i += 1; }
                }
                J::O(o)
            }
            b'[' => {
                self.i += 1;
                let mut a = vec![];
                loop {
                    self.ws();
                    if self.b[self.i] == b']' { self.i += 1; break; }
                    a.push(self.val());
                    self.ws();
                    if self.b[self.i] == b',' { self.i += 1; }
                }
                J::A(a)
            }
            b'"' => {
                self.i += 1;
                let st = self.i;
                while self.b[self.i] != b'"' { self.i += 1; }
                let s = String::from_utf8_lossy(&self.b[st..self.i]).to_string();
                self.i += 1;
                J::S(s)
            }
            _ => {
                let st = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { self.i += 1; }
                J::N(String::from_utf8_lossy(&self.b[st..self.i]).parse().unwrap())
            }
        }
    }
}

pub struct Tensors { pub map: HashMap<String, (Vec<f32>, Vec<usize>)> }

impl Tensors {
    pub fn load(path: &str) -> Self {
        let b = std::fs::read(path).expect("weights file");
        let n = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        let hdr = String::from_utf8_lossy(&b[8..8 + n]).to_string();
        let mut p = P { b: hdr.as_bytes(), i: 0 };
        let root = p.val();
        let mut map = HashMap::new();
        if let J::O(entries) = root {
            for (k, v) in entries {
                if let J::O(fields) = v {
                    let mut offs = (0usize, 0usize);
                    let mut shape = vec![];
                    let mut dtype = String::new();
                    for (f, val) in fields {
                        match (f.as_str(), val) {
                            ("data_offsets", J::A(a)) => {
                                let g = |j: &J| if let J::N(x) = j { *x as usize } else { 0 };
                                offs = (g(&a[0]), g(&a[1]));
                            }
                            ("shape", J::A(a)) => shape = a.iter().map(|j| if let J::N(x) = j { *x as usize } else { 0 }).collect(),
                            ("dtype", J::S(s)) => dtype = s,
                            _ => {}
                        }
                    }
                    assert_eq!(dtype, "F32", "only F32 tensors supported: {k}");
                    let base = 8 + n;
                    let bytes = &b[base + offs.0..base + offs.1];
                    let vals: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    map.insert(k, (vals, shape));
                }
            }
        }
        Tensors { map }
    }
    pub fn get(&self, k: &str) -> &Vec<f32> {
        &self.map.get(k).unwrap_or_else(|| panic!("missing tensor {k}")).0
    }
    pub fn shape(&self, k: &str) -> Vec<usize> {
        self.map.get(k).unwrap_or_else(|| panic!("missing tensor {k}")).1.clone()
    }
}
