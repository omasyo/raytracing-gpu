#![allow(dead_code)]

mod bvh;
mod gpu_types;
mod perlin;

use glam::{Mat4, Vec3, vec3};

use crate::{
    camera::Camera,
    scene::gpu_types::{
        GpuBvhNode, GpuMaterial, GpuPrimRef, GpuQuad, GpuSphere, GpuTexture, GpuTransform,
        MAT_DIELECTRIC, MAT_DIFFUSE_LIGHT, MAT_ISOTROPIC, MAT_LAMBERTIAN, MAT_METAL, TEX_CHECKER,
        TEX_IMAGE, TEX_NOISE, TEX_SOLID,
    },
    util::{random_vector, random_vector_range},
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
    pub textures: Vec<GpuTexture>,
    pub image: Option<ImageData>,
    pub perlin_rand_vec: Vec<[f32; 4]>,
    pub perlin_perm: Vec<u32>,
    pub transforms: Vec<GpuTransform>,
    pub camera: Camera,
}

struct SceneBuilder {
    spheres: Vec<GpuSphere>,
    quads: Vec<GpuQuad>,
    materials: Vec<GpuMaterial>,
    textures: Vec<GpuTexture>,

    transforms: Vec<Mat4>,
}

impl SceneBuilder {
    fn new() -> Self {
        Self {
            spheres: Vec::new(),
            quads: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            transforms: Vec::new(),
        }
    }

    fn build(self, camera: Camera) -> Scene {
        let (nodes, prim_refs) = bvh::build(&self.spheres, &self.quads, &self.transforms);
        let perlin = perlin::generate();

        let transforms_inv: Vec<_> = self
            .transforms
            .iter()
            .map(|t| GpuTransform {
                m: t.inverse().to_cols_array(),
            })
            .collect();

        Scene {
            spheres: self.spheres,
            quads: self.quads,
            materials: self.materials,
            nodes,
            prim_refs,
            textures: self.textures,
            image: None,
            perlin_rand_vec: perlin.rand_vec,
            perlin_perm: perlin.perm,
            transforms: transforms_inv,
            camera,
        }
    }

    fn rotate_y_translate(&mut self, degrees: f32, offset: Vec3) -> i32 {
        let transform =
            Mat4::from_translation(offset) * Mat4::from_rotation_y(degrees.to_radians());

        let id = self.transforms.len() as i32;
        self.transforms.push(transform);
        id
    }

    fn push_material(&mut self, material: GpuMaterial) -> u32 {
        let id = self.materials.len() as u32;
        self.materials.push(material);
        id
    }

    fn push_texture(&mut self, t: GpuTexture) -> i32 {
        let id = self.textures.len() as i32;
        self.textures.push(t);
        id
    }

    fn tex_solid(&mut self, color: Vec3) -> i32 {
        self.push_texture(GpuTexture {
            color0: color.to_array(),
            kind: TEX_SOLID,
            color1: [0.0; 3],
            scale: 0.0,
        })
    }

    fn tex_checker(&mut self, scale: f32, even: Vec3, odd: Vec3) -> i32 {
        self.push_texture(GpuTexture {
            color0: even.to_array(),
            kind: TEX_CHECKER,
            color1: odd.to_array(),
            scale: 1.0 / scale,
        })
    }

    fn tex_noise(&mut self, scale: f32) -> i32 {
        self.push_texture(GpuTexture {
            color0: [1.0; 3],
            kind: TEX_NOISE,
            color1: [0.0; 3],
            scale,
        })
    }

    fn tex_image(&mut self) -> i32 {
        self.push_texture(GpuTexture {
            color0: [1.0; 3],
            kind: TEX_IMAGE,
            color1: [0.0; 3],
            scale: 0.0,
        })
    }

    fn mat_lambertian(&mut self, albedo: Vec3) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_LAMBERTIAN,
            fuzz: 0.0,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn mat_lambertian_textured(&mut self, tex_id: i32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_LAMBERTIAN,
            fuzz: 0.0,
            ior: 0.0,
            tex_id,
            _pad: 0,
        })
    }

    fn mat_metal(&mut self, albedo: Vec3, fuzz: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: albedo.to_array(),
            kind: MAT_METAL,
            fuzz,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn mat_metal_textured(&mut self, tex_id: i32, fuzz: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_METAL,
            fuzz,
            ior: 0.0,
            tex_id,
            _pad: 0,
        })
    }

    fn mat_dielectric(&mut self, ior: f32) -> u32 {
        self.push_material(GpuMaterial {
            albedo: [1.0; 3],
            kind: MAT_DIELECTRIC,
            fuzz: 0.0,
            ior,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn mat_diffuse_light(&mut self, emit: Vec3) -> u32 {
        self.push_material(GpuMaterial {
            albedo: emit.to_array(),
            kind: MAT_DIFFUSE_LIGHT,
            fuzz: 0.0,
            ior: 0.0,
            tex_id: -1,
            _pad: 0,
        })
    }

    fn mat_isotropic(&mut self, albedo: Vec3) -> u32 {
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
        self.sphere_with(center, radius, material_id, -1);
    }

    fn sphere_with(&mut self, center: Vec3, radius: f32, material_id: u32, transform_id: i32) {
        self.sphere_moving_with(center, center, radius, material_id, transform_id);
    }

    fn sphere_moving(&mut self, c0: Vec3, c1: Vec3, radius: f32, material_id: u32) {
        self.sphere_moving_with(c0, c1, radius, material_id, -1);
    }

    fn sphere_moving_with(
        &mut self,
        c0: Vec3,
        c1: Vec3,
        radius: f32,
        material_id: u32,
        transform_id: i32,
    ) {
        self.spheres.push(GpuSphere {
            center0: c0.to_array(),
            radius,
            center1: c1.to_array(),
            material_id,
            transform_id: transform_id,
            _pad: [0; 3],
        });
    }

    fn quad(&mut self, q: Vec3, u: Vec3, v: Vec3, mat_id: u32) {
        self.quad_with(q, u, v, mat_id, -1);
    }

    fn quad_with(&mut self, q: Vec3, u: Vec3, v: Vec3, material_id: u32, transform_id: i32) {
        let n = u.cross(v);
        let normal = n.normalize();
        let w = n / n.dot(n);

        self.quads.push(GpuQuad {
            q: q.to_array(),
            _pad0: 0,
            u: u.to_array(),
            _pad1: 0,
            v: v.to_array(),
            transform_id,
            w: w.to_array(),
            material_id,
            normal: normal.to_array(),
            d: normal.dot(q),
        });
    }

    fn cuboid(&mut self, a: Vec3, b: Vec3, mat_id: u32) {
        self.cuboid_with(a, b, mat_id, -1);
    }

    fn cuboid_with(&mut self, a: Vec3, b: Vec3, material_id: u32, transform_id: i32) {
        let min = vec3(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z));
        let max = vec3(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z));

        let dx = vec3(max.x - min.x, 0.0, 0.0);
        let dy = vec3(0.0, max.y - min.y, 0.0);
        let dz = vec3(0.0, 0.0, max.z - min.z);

        self.quad_with(vec3(min.x, min.y, max.z), dx, dy, material_id, transform_id);
        self.quad_with(
            vec3(max.x, min.y, max.z),
            -dz,
            dy,
            material_id,
            transform_id,
        );
        self.quad_with(
            vec3(max.x, min.y, min.z),
            -dx,
            dy,
            material_id,
            transform_id,
        );
        self.quad_with(vec3(min.x, min.y, min.z), dz, dy, material_id, transform_id);
        self.quad_with(
            vec3(min.x, max.y, max.z),
            dx,
            -dz,
            material_id,
            transform_id,
        );
        self.quad_with(vec3(min.x, min.y, min.z), dx, dz, material_id, transform_id);
    }
}

pub fn bouncing_spheres() -> Scene {
    let mut builder = SceneBuilder::new();

    let ground = builder.mat_lambertian(Vec3::splat(0.5));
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
                    let m = builder.mat_lambertian(albedo);

                    let center2 = center + vec3(0.0, rand::random_range(0.0..=0.5), 0.0);
                    builder.sphere_moving(center, center2, 0.2, m);
                } else if choose_mat < 0.95 {
                    let albedo = random_vector_range(0.5, 1.0);
                    let fuzz = rand::random_range(0.0..=0.5);
                    let m = builder.mat_metal(albedo, fuzz);
                    builder.sphere(center, 0.2, m);
                } else {
                    let m = builder.mat_dielectric(1.5);
                    builder.sphere(center, 0.2, m);
                }
            }
        }
    }

    let m = builder.mat_dielectric(1.5);
    builder.sphere(vec3(0.0, 1.0, 0.0), 1.0, m);
    let m = builder.mat_lambertian(vec3(0.4, 0.2, 0.1));
    builder.sphere(vec3(-4.0, 1.0, 0.0), 1.0, m);
    let m = builder.mat_metal(vec3(0.7, 0.6, 0.5), 0.0);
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

pub fn checkered_spheres() -> Scene {
    let mut builder = SceneBuilder::new();

    let checker = builder.tex_checker(0.32, vec3(0.2, 0.3, 0.1), vec3(0.9, 0.9, 0.9));
    let material = builder.mat_lambertian_textured(checker);
    builder.sphere(vec3(0.0, -10.0, 0.0), 10.0, material);

    builder.sphere(vec3(0.0, 10.0, 0.0), 10.0, material);

    let camera = Camera {
        look_from: vec3(13.0, 2.0, 3.0),
        look_at: vec3(0.0, 0.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };

    builder.build(camera)
}

pub fn earth() -> Scene {
    let mut builder = SceneBuilder::new();

    let tex = builder.tex_image();
    let globe = builder.mat_lambertian_textured(tex);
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
    scene.image = Some(load_texture!("../../assets/earthmap.jpg"));
    scene
}

pub fn perlin_spheres() -> Scene {
    let mut builder = SceneBuilder::new();
    let noise = builder.tex_noise(4.0);
    let mat = builder.mat_lambertian_textured(noise);
    builder.sphere(vec3(0.0, -1000.0, 0.0), 1000.0, mat);
    builder.sphere(vec3(0.0, 2.0, 0.0), 2.0, mat);

    let camera = Camera {
        look_from: vec3(13.0, 2.0, 3.0),
        look_at: vec3(0.0, 0.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };

    builder.build(camera)
}

pub fn quads() -> Scene {
    let mut builder = SceneBuilder::new();

    // Left red
    let red = builder.mat_lambertian(vec3(1.0, 0.2, 0.2));
    builder.quad(
        vec3(-3.0, -2.0, 5.0),
        vec3(0.0, 0.0, -4.0),
        vec3(0.0, 4.0, 0.0),
        red,
    );

    // Back green
    let green = builder.mat_lambertian(vec3(0.2, 1.0, 0.2));
    builder.quad(
        vec3(-2.0, -2.0, 0.0),
        vec3(4.0, 0.0, 0.0),
        vec3(0.0, 4.0, 0.0),
        green,
    );

    // Right blue
    let blue = builder.mat_lambertian(vec3(0.2, 0.2, 1.0));
    builder.quad(
        vec3(3.0, -2.0, 1.0),
        vec3(0.0, 0.0, 4.0),
        vec3(0.0, 4.0, 0.0),
        blue,
    );

    // Upper orange
    let orange = builder.mat_lambertian(vec3(1.0, 0.5, 0.0));
    builder.quad(
        vec3(-2.0, 3.0, 1.0),
        vec3(4.0, 0.0, 0.0),
        vec3(0.0, 0.0, 4.0),
        orange,
    );

    // Lower teal
    let teal = builder.mat_lambertian(vec3(0.2, 0.8, 0.8));
    builder.quad(
        vec3(-2.0, -3.0, 5.0),
        vec3(4.0, 0.0, 0.0),
        vec3(0.0, 0.0, -4.0),
        teal,
    );

    let camera = Camera {
        look_from: vec3(0.0, 0.0, 9.0),
        look_at: vec3(0.0, 0.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 80.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };

    builder.build(camera)
}

pub fn simple_light() -> Scene {
    let mut builder = SceneBuilder::new();

    let noise = builder.tex_noise(4.0);
    let perlin = builder.mat_lambertian_textured(noise);
    builder.sphere(vec3(0.0, -1_000.0, 0.0), 1_000.0, perlin);
    builder.sphere(vec3(0.0, 2.0, 0.0), 2.0, perlin);

    let light = builder.mat_diffuse_light(Vec3::splat(4.0));
    builder.sphere(vec3(0.0, 7.0, 0.0), 2.0, light.clone());

    builder.quad(
        vec3(3.0, 1.0, -2.0),
        vec3(2.0, 0.0, 0.0),
        vec3(0.0, 2.0, 0.0),
        light,
    );

    let camera = Camera {
        look_from: vec3(26.0, 3.0, 6.0),
        look_at: vec3(0.0, 2.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: Vec3::ZERO,
    };

    builder.build(camera)
}

pub fn cornell_box() -> Scene {
    let mut builder = SceneBuilder::new();

    let red = builder.mat_lambertian(vec3(0.65, 0.05, 0.05));
    let white = builder.mat_lambertian(vec3(0.73, 0.73, 0.73));
    let green = builder.mat_lambertian(vec3(0.12, 0.45, 0.15));
    let light = builder.mat_diffuse_light(Vec3::splat(15.0));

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

    let tall = builder.rotate_y_translate(15.0, vec3(265.0, 0.0, 295.0));
    builder.cuboid_with(vec3(0.0, 0.0, 0.0), vec3(165.0, 330.0, 165.0), white, tall);
    let short = builder.rotate_y_translate(-18.0, vec3(130.0, 0.0, 65.0));
    builder.cuboid_with(vec3(0.0, 0.0, 0.0), vec3(165.0, 165.0, 165.0), white, short);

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

pub fn final_scene() -> Scene {
    let mut b = SceneBuilder::new();

    // 1. Ground: a 20×20 grid of boxes with random heights.
    let ground = b.mat_lambertian(vec3(0.48, 0.83, 0.53));
    let boxes_per_side = 20;
    for i in 0..boxes_per_side {
        for j in 0..boxes_per_side {
            let w = 100.0;
            let x0 = -1000.0 + i as f32 * w;
            let z0 = -1000.0 + j as f32 * w;
            let x1 = x0 + w;
            let y1 = rand::random_range(1.0..101.0);
            let z1 = z0 + w;
            b.cuboid(vec3(x0, 0.0, z0), vec3(x1, y1, z1), ground);
        }
    }

    // 2. Ceiling area light.
    let light = b.mat_diffuse_light(vec3(7.0, 7.0, 7.0));
    b.quad(
        vec3(123.0, 554.0, 147.0),
        vec3(300.0, 0.0, 0.0),
        vec3(0.0, 0.0, 265.0),
        light,
    );

    // 3. Moving sphere (motion blur).
    let moving = b.mat_lambertian(vec3(0.7, 0.3, 0.1));
    let c1 = vec3(400.0, 400.0, 200.0);
    b.sphere_moving(c1, c1 + vec3(30.0, 0.0, 0.0), 50.0, moving);

    // 4. Glass, 5. fuzzy metal.
    let glass = b.mat_dielectric(1.5);
    b.sphere(vec3(260.0, 150.0, 45.0), 50.0, glass);
    let metal = b.mat_metal(vec3(0.8, 0.8, 0.9), 1.0);
    b.sphere(vec3(0.0, 150.0, 45.0), 50.0, metal);

    // 6. A glass shell with blue fog inside it (sphere-bounded volume).
    let shell = b.mat_dielectric(1.5);
    b.sphere(vec3(360.0, 150.0, 45.0), 70.0, shell);
    // b.medium_sphere(vec3(360.0, 150.0, 45.0), 70.0, 0.2, vec3(0.2, 0.4, 0.9), -1);

    // 7. A huge, very thin haze filling the whole world.
    // b.medium_sphere(vec3(0.0, 0.0, 0.0), 5000.0, 0.0001, vec3(1.0, 1.0, 1.0), -1);

    // 8. Earth-textured sphere, 9. Perlin sphere.
    let earth_tex = b.tex_image();
    let earth_mat = b.mat_lambertian_textured(earth_tex);
    b.sphere(vec3(400.0, 200.0, 400.0), 100.0, earth_mat);
    let perlin = b.tex_noise(0.2);
    let perlin_mat = b.mat_lambertian_textured(perlin);
    b.sphere(vec3(220.0, 280.0, 300.0), 80.0, perlin_mat);

    // 10. A cluster of 1000 small spheres, rotated + translated as a group (all
    // share one transform, the per-primitive analog of wrapping a sub-BVH).
    let white = b.mat_lambertian(vec3(0.73, 0.73, 0.73));
    let cluster = b.rotate_y_translate(15.0, vec3(-100.0, 270.0, 395.0));
    for _ in 0..1000 {
        b.sphere_with(random_vector_range(0.0, 165.0), 10.0, white, cluster);
    }

    let camera = Camera {
        look_from: vec3(478.0, 278.0, -600.0),
        look_at: vec3(278.0, 278.0, 0.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 40.0,
        focus_dist: 10.0,
        background: Vec3::ZERO,
    };

    let mut scene = b.build(camera);
    scene.image = Some(load_texture!("../../assets/earthmap.jpg"));
    scene
}

pub fn test() -> Scene {
    let mut builder = SceneBuilder::new();

    let ground = builder.mat_lambertian(Vec3::splat(0.5));
    builder.sphere(vec3(0.0, -1000.0, 0.0), 1000.0, ground);

    let m = builder.mat_dielectric(1.5);
    builder.sphere(vec3(0.0, 1.0, 0.0), 1.0, m);
    let m = builder.mat_lambertian(vec3(0.4, 0.2, 0.1));
    builder.sphere(vec3(-4.0, 1.0, 0.0), 1.0, m);

    let checker = builder.tex_checker(0.32, vec3(0.2, 0.3, 0.1), vec3(0.9, 0.9, 0.9));
    let material = builder.mat_metal_textured(checker, 0.0);
    let translate = builder.rotate_y_translate(0.0, vec3(0.0, 0.0, 2.0));

    builder.sphere_with(vec3(4.0, 1.0, 0.0), 1.0, material, translate);

    let camera = Camera {
        look_from: vec3(13.0, 2.0, 3.0),
        look_at: vec3(0.0, 0.0, -1.0),
        up: vec3(0.0, 1.0, 0.0),
        v_fov: 20.0,
        focus_dist: 10.0,
        background: vec3(0.7, 0.8, 1.0),
    };

    let mut scene = builder.build(camera);
    scene.image = Some(load_texture!("../../assets/earthmap.jpg"));
    scene
}
