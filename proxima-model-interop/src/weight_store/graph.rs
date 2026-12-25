//! Persistent pre-binding IR. No weights, placement handles or session data.
//! A miss, incompatible executable or damaged entry always takes normal lowering.
use super::*;
use conflaguration::Settings;
use proxima_tensor::TensorError;
use proxima_tensor::spec::{ForwardProgram, ModelDescriptor};
use xxhash_rust::xxh3::xxh3_128_with_seed;

pub(super) const EXTENSION: &str = "graph";
const GRAPH_VERSION: u32 = 2;
const TRAILER: usize = size_of::<u128>();

struct GraphStore {
    path: PathBuf,
    key: u128,
    budget: u64,
    age: Duration,
}

impl GraphStore {
    fn configured(descriptor: &ModelDescriptor, cut: bool) -> Option<Self> {
        let settings = crate::ServingSettings::from_env().ok()?;
        let dir = settings.weight_store_dir()?;
        let budget = settings.weight_store_budget_bytes;
        if budget == 0 {
            return None;
        }
        let binary = fs::metadata(std::env::current_exe().ok()?).ok()?;
        let stamp = binary
            .modified()
            .ok()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .ok()?;
        let mut hash = Xxh3::new();
        hash.update(&GRAPH_VERSION.to_le_bytes());
        hash.update(&binary.len().to_le_bytes());
        hash.update(&stamp.as_nanos().to_le_bytes());
        hash.update(&[u8::from(cut)]);
        hash.update(&serde_json::to_vec(descriptor).ok()?);
        let key = hash.digest128();
        Some(Self {
            path: store_path(&dir, key).with_extension(EXTENSION),
            key,
            budget,
            age: Duration::from_secs(settings.weight_store_torn_age_secs),
        })
    }

    fn digest(&self, payload: &[u8]) -> [u8; TRAILER] {
        xxh3_128_with_seed(payload, (self.key ^ (self.key >> u64::BITS)) as u64).to_le_bytes()
    }

    fn read(&self) -> Option<ForwardProgram> {
        let file = File::open(&self.path).ok()?;
        let len = file.metadata().ok()?.len();
        if len > self.budget || len <= TRAILER as u64 {
            return None;
        }
        // SAFETY: published files are immutable. Writers replace by rename.
        let bytes = unsafe { memmap2::Mmap::map(&file) }.ok()?;
        let (payload, digest) = bytes.split_at(bytes.len().checked_sub(TRAILER)?);
        if self.digest(payload) != digest {
            return None;
        }
        let graph: ForwardProgram = serde_json::from_slice(payload).ok()?;
        touch(&self.path);
        Some(graph)
    }

    fn write(&self, graph: &ForwardProgram) -> Option<()> {
        let mut payload = serde_json::to_vec(graph).ok()?;
        if payload.len().checked_add(TRAILER)? as u64 > self.budget {
            return None;
        }
        payload.extend_from_slice(&self.digest(&payload));
        publish_entry(
            self.path.parent()?,
            self.key,
            &payload,
            self.budget,
            self.age,
            EXTENSION,
        )
        .ok()?;
        Some(())
    }
}

pub(crate) fn build_forward(descriptor: &ModelDescriptor) -> Result<ForwardProgram, TensorError> {
    build_forward_with_row_cut(descriptor, false)
}

pub(crate) fn build_forward_with_row_cut(
    descriptor: &ModelDescriptor,
    cut: bool,
) -> Result<ForwardProgram, TensorError> {
    let store = GraphStore::configured(descriptor, cut);
    if let Some(graph) = store.as_ref().and_then(GraphStore::read) {
        return Ok(graph);
    }
    let graph = proxima_tensor::spec::build_forward_with_row_cut(descriptor, cut)?;
    if let Some(store) = store {
        let _ = store.write(&graph);
    }
    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_tensor::op::NodeId;

    #[test]
    fn graph_reopens_and_rejects_changed_key_truncation_or_corruption() {
        let directory = tempfile::tempdir().expect("private graph store");
        let key = 7;
        let mut store = GraphStore {
            path: store_path(directory.path(), key).with_extension(EXTENSION),
            key,
            budget: u64::MAX,
            age: Duration::MAX,
        };
        let mut program = Vec::new();
        let logits = proxima_tensor::spec::input_leaf(
            &mut program,
            proxima_numeric::NumericFormat::host_element().to_dtype().expect("host dtype"),
            alloc::vec![proxima_tensor::Extent::Static(1)],
            "scores",
        );
        program.push(proxima_tensor::Op::Constant {
            dtype: program[logits.0 as usize].dtype(),
            shape: Vec::new(),
            value: proxima_tensor::op::ConstantLiteral::NEG_INFINITY,
        });
        let graph = ForwardProgram {
            program,
            logits,
            layer_roots: Vec::new(),
            moe_sites: Default::default(),
            layer_residuals: Vec::new(),
            hidden: Some(NodeId(0)),
            duplicate_head_roots: Vec::new(),
            layer_diagnostics: Vec::new(),
            readouts: None,
        };
        store.write(&graph).expect("publish");
        let loaded = store.read().expect("reload graph");
        assert_eq!(loaded.program, graph.program);
        assert_eq!(loaded.logits, graph.logits);
        store.key += 1;
        assert!(store.read().is_none());
        store.key = key;
        let mut bytes = fs::read(&store.path).expect("read");
        bytes[0] ^= 1;
        fs::write(&store.path, &bytes).expect("damage");
        assert!(store.read().is_none());
        fs::write(&store.path, &bytes[..TRAILER]).expect("truncate");
        assert!(store.read().is_none());
        store.write(&graph).expect("replace");
        assert_eq!(store.read().expect("healed").program, graph.program);
    }
}
