use glam::{Vec3, vec3};

use crate::{
    camera::Camera,
    scene::gpu_types::{GpuMaterial, GpuSphere, MAT_DIELECTRIC, MAT_LAMBERTIAN, MAT_METAL},
};

mod gpu_types;

pub struct Scene {
    pub spheres: Vec<GpuSphere>,
    pub materials: Vec<GpuMaterial>,
    pub camera: Camera,
}

struct SceneBuilder {
    spheres: Vec<GpuSphere>,
    materials: Vec<GpuMaterial>,
}

impl SceneBuilder {
    fn new() -> Self {
        Self {
            spheres: Vec::new(),
            materials: Vec::new(),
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
            _pad: [0, 2],
        })
    }

    fn metal(&mut self, albedo: Vec3, fuzz: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_METAL,
            fuzz,
            ior: 0.0,
            _pad: [0; 2],
        })
    }

    fn dielectric(&mut self, ior: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_DIELECTRIC,
            fuzz: 0.0,
            ior,
            _pad: [0; 2],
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

    Scene {
        spheres: builder.spheres,
        materials: builder.materials,
        camera: camera,
    }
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
