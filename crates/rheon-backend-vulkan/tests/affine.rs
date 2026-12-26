//! Shared direct, transposed, biased, grouped and embedding comparisons.
#![cfg(target_os = "linux")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::Backend;
use rheon_quant_mlx::testing::products;

#[test]
#[ignore = "needs a Vulkan device"]
fn products_and_embeddings_equal_the_cpus_bytes() {
    products::products_and_embeddings_equal_the_cpus_bytes(&Backend::new().unwrap(), &Cpu::new());
}

#[test]
#[ignore = "needs a Vulkan device"]
fn rounded_weights_need_bf16_scales_and_activations() {
    products::rounded_weights_need_bf16_scales_and_activations(&Backend::new().unwrap());
}

#[test]
#[ignore = "needs a Vulkan device"]
fn a_matrix_must_be_the_shape_it_says() {
    products::a_matrix_must_be_the_shape_it_says(&Backend::new().unwrap());
}

#[test]
#[ignore = "needs a Vulkan device"]
fn a_row_is_the_same_alone_and_with_others() {
    products::a_row_is_the_same_alone_and_with_others(&Backend::new().unwrap());
}

#[test]
#[ignore = "needs a Vulkan device"]
fn grouped_products_are_each_groups_own() {
    products::grouped_products_are_each_groups_own(&Backend::new().unwrap(), &Cpu::new());
}
