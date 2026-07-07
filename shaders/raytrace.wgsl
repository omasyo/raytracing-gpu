struct Camera {
    pixel00_loc: vec3<f32>,
    pixel_delta_u: vec3<f32>,
    pixel_delta_v: vec3<f32>,
    center: vec3<f32>,
    background: vec3<f32>,
}

@group(0) @binding(0)
var output: texture_storage_2d<rgba8unorm, write>;

@group(0) @binding(1)
var<uniform> camera: Camera;

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
}

fn ray_at(r: Ray, t: f32) -> vec3<f32> {
    return r.origin + (t * r.dir);
}

fn get_ray(px: u32, py: u32) -> Ray {
    let pixel_center = camera.pixel00_loc
    + (f32(px) * camera.pixel_delta_u)
    + (f32(py) * camera.pixel_delta_v);
    return Ray(camera.center, pixel_center - camera.center);
}

fn hit_sphere(center: vec3<f32>, radius: f32, r: Ray) -> f32 {
    let oc = center - r.origin;
    let a = dot(r.dir, r.dir);
    let h = dot(r.dir, oc);
    let c = dot(oc, oc) - radius * radius;
    let discriminant = h * h - a * c;
    if discriminant < 0.0 {
        return -1.0;
    }
    return (h - sqrt(discriminant)) / a;
}

fn ray_color(r: Ray) -> vec3<f32> {
    let t = hit_sphere(vec3(0.0, 0.0, 0.0), 1.0, r);
    if t > 0.0 {
        let n = normalize(ray_at(r, t));
        return 0.5 * (n + vec3(1.0));
    }

    let unit_dir = normalize(r.dir);
    let a = 0.5 * (unit_dir.y + 1.0);
    return mix(vec3(1.0, 1.0, 1.0), camera.background, a);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dimensions = textureDimensions(output);

    if gid.x >= dimensions.x || gid.y >= dimensions.y {
        return;
    }

    let ray = get_ray(gid.x, gid.y);
    let color = ray_color(ray);
    textureStore(output, gid.xy, vec4(color, 1.0));
}
