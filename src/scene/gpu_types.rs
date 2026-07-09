use bytemuck::{Pod, Zeroable};

pub const MAT_LAMBERTIAN: u32 = 0;
pub const MAT_METAL: u32 = 1;
pub const MAT_DIELECTRIC: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuSphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub material_id: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub albedo: [f32; 3],
    pub kind: u32,
    pub fuzz: f32,
    pub ior: f32,
    pub _pad: [u32; 2],
}

// Compile-time proof the strides are what WGSL expects (32 bytes each). If a field
// is added without fixing the padding, the build fails here instead of rendering
// garbage.
const _: () = assert!(std::mem::size_of::<GpuSphere>() == 32);
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 32);
