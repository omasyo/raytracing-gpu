use bytemuck::{Pod, Zeroable};

pub const MAT_LAMBERTIAN: u32 = 0;
pub const MAT_METAL: u32 = 1;
pub const MAT_DIELECTRIC: u32 = 2;
pub const MAT_DIFFUSE_LIGHT: u32 = 3;
pub const MAT_ISOTROPIC: u32 = 4;

pub const TEX_SOLID: u32 = 0;
pub const TEX_CHECKER: u32 = 1;
pub const TEX_IMAGE: u32 = 2;
pub const TEX_NOISE: u32 = 3;

pub const PRIM_SPHERE: u32 = 0;
pub const PRIM_QUAD: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub albedo: [f32; 3],
    pub kind: u32,
    pub fuzz: f32,
    pub ior: f32,
    pub tex_id: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuTexture {
    pub color0: [f32; 3],
    pub kind: u32,
    pub color1: [f32; 3],
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuSphere {
    pub center0: [f32; 3],
    pub radius: f32,
    pub center1: [f32; 3],
    pub material_id: u32,
    pub transform_id: i32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuQuad {
    pub q: [f32; 3],
    pub _pad0: u32,
    pub u: [f32; 3],
    pub _pad1: u32,
    pub v: [f32; 3],
    pub transform_id: i32,
    pub w: [f32; 3],
    pub material_id: u32,
    pub normal: [f32; 3],
    pub d: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuTransform {
    pub m: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left: u32,
    pub aabb_max: [f32; 3],
    pub right: u32,
    pub count: u32,
    pub _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuPrimRef {
    pub kind: u32,
    pub index: u32,
}

// Compile-time proof the strides are what WGSL expects (32 bytes each). If a field
// is added without fixing the padding, the build fails here instead of rendering
// garbage.
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 32);
const _: () = assert!(std::mem::size_of::<GpuTexture>() == 32);
const _: () = assert!(std::mem::size_of::<GpuSphere>() == 48);
const _: () = assert!(std::mem::size_of::<GpuQuad>() == 80);
const _: () = assert!(std::mem::size_of::<GpuBvhNode>() == 48);
const _: () = assert!(std::mem::size_of::<GpuPrimRef>() == 8);
const _: () = assert!(std::mem::size_of::<GpuTransform>() == 64);
