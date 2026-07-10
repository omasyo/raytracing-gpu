mod bvh;
mod gpu_types;

use glam::{Vec3, vec3};

use crate::{
    camera::Camera,
    scene::gpu_types::{
        GpuBvhNode, GpuMaterial, GpuPrimRef, GpuQuad, GpuSphere, MAT_DIELECTRIC, MAT_DIFFUSE_LIGHT,
        MAT_ISOTROPIC, MAT_LAMBERTIAN, MAT_METAL,
    },
};

macro_rules! load_texture {
    ($path:expr) => {{
        let bytes = include_bytes!($path);
        let img = image::load_from_memory(bytes)
            .expect(concat!("failed to decode ", $path))
            .to_rgba8();
        ImageData {
            width: img.width(),
            height: img.height(),
            pixels: img.into_raw(),
        }
    }};
}

pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

pub struct Scene {
    pub spheres: Vec<GpuSphere>,
    pub quads: Vec<GpuQuad>,
    pub materials: Vec<GpuMaterial>,
    pub nodes: Vec<GpuBvhNode>,
    pub prim_refs: Vec<GpuPrimRef>,
    pub texture: Option<ImageData>,
    pub camera: Camera,
}

struct SceneBuilder {
    spheres: Vec<GpuSphere>,
    quads: Vec<GpuQuad>,
    materials: Vec<GpuMaterial>,
}

impl SceneBuilder {
    fn new() -> Self {
        Self {
            spheres: Vec::new(),
            quads: Vec::new(),
            materials: Vec::new(),
        }
    }

    fn build(self, camera: Camera) -> Scene {
        let (nodes, prim_refs) = bvh::build(&self.spheres, &self.quads);

        Scene {
            spheres: self.spheres,
            quads: self.quads,
            materials: self.materials,
            nodes,
            prim_refs,
            texture: None,
            camera,
        }
    }

    fn push_material(&mut self, material: GpuMaterial) -> u32 {
        let id = self.materials.len() as u32;
        self.materials.push(material);
        id
    }

    fn lambertian(&mut self, albedo: Vec3) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_LAMBERTIAN,
            fuzz: 0.0,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn lambertian_textured(&mut self, tex_id: i32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_LAMBERTIAN,
            fuzz: 0.0,
            ior: 0.0,
            tex_id,
            _pad: 0,
        })
    }

    fn metal(&mut self, albedo: Vec3, fuzz: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_METAL,
            fuzz,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn dielectric(&mut self, ior: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_DIELECTRIC,
            fuzz: 0.0,
            ior,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn diffuse_light(&mut self, emit: Vec3) -> u32 {
        self.push_material(GpuMaterial {
            albedo: emit.to_array(),
            kind: MAT_DIFFUSE_LIGHT,
            fuzz: 0.0,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn isotropic(&mut self, albedo: Vec3) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_ISOTROPIC,
            fuzz: 0.0,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn sphere(&mut self, center: Vec3, radius: f32, material_id: u32) {
        self.spheres.push(GpuSphere {
            center: center.to_array(),
            radius,
            material_id,
            _pad: [0; 3],
        });
    }

    fn quad(&mut self, q: Vec3, u: Vec3, v: Vec3, material_id: u32) {
        let n = u.cross(v);
        let normal = n.normalize();
        let w = n / n.dot(n);

        self.quads.push(GpuQuad {
            q: q.to_array(),
            _pad0: 0,
            u: u.to_array(),
            _pad1: 0,
            v: v.to_array(),
            _pad2: 0,
            w: w.to_array(),
            material_id,
            normal: normal.to_array(),
            d: normal.dot(q),
        });
    }

    fn cuboid(&mut self, a: Vec3, b: Vec3, material_id: u32) {
        let min = Vec3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z));
        let max = Vec3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z));

        let dx = vec3(max.x - min.x, 0.0, 0.0);
        let dy = vec3(0.0, max.y - min.y, 0.0);
        let dz = vec3(0.0, 0.0, max.z - min.z);

        self.quad(vec3(min.x, min.y, max.z), dx, dy, material_id);
        self.quad(vec3(max.x, min.y, max.z), -dz, dy, material_id);
        self.quad(vec3(max.x, min.y, min.z), -dx, dy, material_id);
        self.quad(vec3(min.x, min.y, min.z), dz, dy, material_id);
        self.quad(vec3(min.x, max.y, max.z), dx, -dz, material_id);
        self.quad(vec3(min.x, min.y, min.z), dx, dz, material_id);
    }
}

pub fn bouncing_spheres() -> Scene {
    let mut builder = SceneBuilder::new();

    let ground = builder.lambertian(Vec3::splat(0.5));
    builder.sphere(vec3(0.0, -1000.0, 0.0), 1000.0, ground);

    for a in -11..11 {
        for b in -11..11 {
            let choose_mat = rand::random::<f32>();
            let center = vec3(
                (a as f32) + 0.9 * rand::random::<f32>(),
                0.2,
                (b as f32) + 0.9 * rand::random::<f32>(),
            );

            if (center - vec3(4.0, 0.2, 0.0)).length() > 0.9 {
                if choose_mat < 0.8 {
                    let albedo = random_vector() * random_vector();
                    let m = builder.lambertian(albedo);
                    builder.sphere(center, 0.2, m);
                } else if choose_mat < 0.95 {
                    let albedo = random_vector_range(0.5, 1.0);
                    let fuzz = rand::random_range(0.0..=0.5);
                    let m = builder.metal(albedo, fuzz);
                    builder.sphere(center, 0.2, m);
                } else {
                    let m = builder.dielectric(1.5);
                    builder.sphere(center, 0.2, m);
                }
            }
        }
    }

    let m = builder.dielectric(1.5);
    builder.sphere(vec3(0.0, 1.0, 0.0), 1.0, m);
    let m = builder.lambertian(vec3(0.4, 0.2, 0.1));
    builder.sphere(vec3(-4.0, 1.0, 0.0), 1.0, m);
    let m = builder.metal(vec3(0.7, 0.6, 0.5), 0.0);
    builder.sphere(vec3(4.0, 1.0, 0.0), 1.0, m);

    let camera = Camera {
        look_from: vec3(13.0, 2.0, 3.0),
        look_at: vec3(0.0, 0.0, -1.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };

    builder.build(camera)
}

pub fn earth() -> Scene {
    let mut builder = SceneBuilder::new();
    let globe = builder.lambertian_textured(0);
    builder.sphere(vec3(0.0, 0.0, 0.0), 2.0, globe);

    let camera = Camera {
        look_from: vec3(0.0, 0.0, 12.0),
        look_at: vec3(0.0, 0.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };
    let mut scene = builder.build(camera);
    scene.texture = Some(load_texture!("../../assets/earthmap.jpg"));
    scene
}

pub fn cornell_box() -> Scene {
    let mut builder = SceneBuilder::new();

    let red = builder.lambertian(Vec3::new(0.65, 0.05, 0.05));
    let white = builder.lambertian(Vec3::new(0.73, 0.73, 0.73));
    let green = builder.lambertian(Vec3::new(0.12, 0.45, 0.15));
    let light = builder.diffuse_light(Vec3::splat(15.0));

    builder.quad(
        vec3(555.0, 0.0, 0.0),
        vec3(0.0, 555.0, 0.0),
        vec3(0.0, 0.0, 555.0),
        green,
    );
    builder.quad(
        vec3(0.0, 0.0, 0.0),
        vec3(0.0, 555.0, 0.0),
        vec3(0.0, 0.0, 555.0),
        red,
    );
    builder.quad(
        vec3(343.0, 554.0, 332.0),
        vec3(-130.0, 0.0, 0.0),
        vec3(0.0, 0.0, -105.0),
        light,
    );
    builder.quad(
        vec3(0.0, 0.0, 0.0),
        vec3(555.0, 0.0, 0.0),
        vec3(0.0, 0.0, 555.0),
        white.clone(),
    );
    builder.quad(
        vec3(555.0, 555.0, 555.0),
        vec3(-555.0, 0.0, 0.0),
        vec3(0.0, 0.0, -555.0),
        white.clone(),
    );
    builder.quad(
        vec3(0.0, 0.0, 555.0),
        vec3(555.0, 0.0, 0.0),
        vec3(0.0, 555.0, 0.0),
        white.clone(),
    );

    builder.quad(
        vec3(343.0, 554.0, 332.0),
        vec3(-130.0, 0.0, 0.0),
        vec3(0.0, 0.0, -105.0),
        light,
    );

    builder.cuboid(vec3(265.0, 0.0, 295.0), vec3(430.0, 330.0, 460.0), white);
    builder.cuboid(vec3(130.0, 0.0, 65.0), vec3(295.0, 165.0, 230.0), white);

    let camera = Camera {
        look_from: vec3(278.0, 278.0, -800.0),
        look_at: vec3(278.0, 278.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 40.0,
        focus_dist: 10.0,
        background: Vec3::ZERO,
    };

    builder.build(camera)
}

fn random_vector() -> Vec3 {
    Vec3 {
        x: rand::random::<f32>(),
        y: rand::random::<f32>(),
        z: rand::random::<f32>(),
    }
}

fn random_vector_range(min: f32, max: f32) -> Vec3 {
    Vec3 {
        x: rand::random_range(min..=max),
        y: rand::random_range(min..=max),
        z: rand::random_range(min..=max),
    }
}
