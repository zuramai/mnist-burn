use burn::{
    backend::{Autodiff, Wgpu},
    data::dataset::{Dataset, vision::MnistDataset},
    optim::AdamConfig,
};

use crate::model::ModelConfig;

pub mod model;
pub mod training;

fn main() {
    type MyBackend = Wgpu<f32, i32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;
    let device = burn::backend::wgpu::WgpuDevice::default();
    let artifact_dir = "/tmp/guide";

    let config = training::TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new());
    // training::train::<MyAutodiffBackend>(artifact_dir, config, device);

    crate::model::infer::<MyBackend>(&artifact_dir, device, MnistDataset::test().get(42).unwrap())
}
