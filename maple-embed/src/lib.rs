//! maple-embed — ONNX inference: face detection and embedding, image and
//! sentence embedders, and the DINOv2 session engine.
//!
//! Nothing here opens the library database. Callers in `maple-db` decide what
//! to infer and store the results; this crate only turns pixels or text into
//! numbers. That split keeps `ort` and its build-time backend choice (the
//! `cpu` and `gpu` features) in one crate, and lets inference be tested
//! without a database.
//!
//! # Architecture
//!
//! ```text
//! ModelFactory  ──builds──▶  Box<dyn DetectionModel>
//!                              (OnnxFaceDetector)
//!                                  │
//!                                  ├── OnnxSession (detector)
//!                                  │     └── ort::Session + device EPs
//!                                  │
//!                                  └── Option<Box<dyn EmbeddingModel>>
//!                                        (OnnxFaceEmbedder)
//!                                            └── OnnxSession (embedder)
//! ```
//!
//! # Extending with new model types
//!
//! 1. Add a new trait to [`embedding`] (e.g. `TextEmbeddingModel`) or create
//!    a new sub-module.
//! 2. Implement the trait in a concrete struct backed by [`OnnxSession`].
//! 3. Expose a `build_*` method on [`ModelFactory`].
//!
//! The [`Preprocessor`] pipeline handles all tensor format conversions so that
//! concrete model structs stay focused on inference logic.

mod dino;
pub mod detection;
pub mod device;
pub mod embedding;
pub mod factory;
pub mod hub;
pub mod image_embedder;
pub mod preprocessor;
pub mod scrfd;
pub mod session;

pub use detection::{DetectionModel, OnnxFaceDetector};
pub use device::ModelDevice;
pub use scrfd::ScrfdDetector;
pub use embedding::{EmbeddingModel, OnnxFaceEmbedder, OnnxTextEmbedder, TextEmbeddingModel};
pub use factory::ModelFactory;
pub use hub::{fetch_image_model, fetch_sentence_model};
pub use image_embedder::{cosine_similarity as image_cosine_similarity, OnnxImageEmbedder};
pub use preprocessor::{Preprocessor, PreprocessStep};
pub use session::OnnxSession;
pub use dino::DinoEngine;

use maple_state::StackSettings;

/// A single face detected in an image.
pub struct DetectedFace {
    /// Normalised bounding box `[x1, y1, x2, y2]` each in `[0, 1]`.
    pub bbox: [f32; 4],
    /// L2-normalised 512-dim ArcFace embedding, or empty if no embedder configured.
    pub embedding: Vec<f32>,
    /// Detector confidence score.
    pub confidence: f32,
}

/// Load the ONNX image embedder for `settings`, fetching the model from
/// HuggingFace Hub if `onnx_file` isn't already an existing absolute path.
///
/// The background hasher, the import scan and [`DinoEngine`] all load through
/// here, so each computes embeddings with the same model and preprocessing.
pub fn load_image_embedder(settings: &StackSettings) -> anyhow::Result<OnnxImageEmbedder> {
    let onnx_path = {
        let p = std::path::Path::new(&settings.onnx_file);
        if p.is_absolute() && p.exists() {
            p.to_path_buf()
        } else {
            fetch_image_model(&settings.model_repo, &settings.onnx_file)?
        }
    };
    let device: ModelDevice = settings.device.parse().unwrap_or_default();
    OnnxImageEmbedder::load(
        &onnx_path,
        &device,
        settings.shortest_edge,
        settings.image_size,
        settings.image_mean,
        settings.image_std,
    )
}
