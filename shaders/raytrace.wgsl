const PI = 3.1415926535897932;
const MAX_DEPTH = 50u;
const SAMPLES_PER_FRAME = 1u;
const T_MIN = 0.001;
const EPSILON = 1e-8;
const INF = 1e30;

struct Camera {
    pixel00_loc: vec3<f32>,
    pixel_delta_u: vec3<f32>,
    pixel_delta_v: vec3<f32>,
    center: vec3<f32>,
    background: vec3<f32>,
    frame_index: u32,
}

@group(0) @binding(0) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> camera: Camera;
@group(0) @binding(2) var<storage, read_write> accum: array<vec3<f32>>; //Note: I think this still occupies/aligns to 16

// ---------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------
// On the GPU there is no shared RNG state — thousands of invocations run at once.
// Instead, randomness is a *hash of coordinates*: we derive a per-invocation seed
// from (pixel, sample), then advance a small PCG state for each value we need.
// Reproducible and embarrassingly parallel.

// Scramble a structured seed (wang hash) so nearby pixels/samples decorrelate.
fn init_rng(pixel_index: u32, salt: u32) -> u32 {
    var seed = pixel_index + salt * 0x9e3779b9u;
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

// PCG: advance state, return a well-mixed u32.
fn pcg(state: ptr<function, u32>) -> u32 {
    let s = *state;
    *state = s * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform float in [0, 1).
fn rand_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg(state)) / 4294967296.0; // 2^32
}

fn random_unit_vector(state: ptr<function, u32>) -> vec3<f32> {
    let z = rand_f32(state) * 2.0 - 1.0;
    let a = rand_f32(state) * 2.0 * PI;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3(r * cos(a), r * sin(a), z);
}

// --- Low-discrepancy sampling (S6) -----------------------------------------
// White noise clumps; a low-discrepancy sequence spreads samples evenly, so the
// anti-aliasing converges faster. We use the R2 sequence: an additive recurrence
// with the "plastic constant", which is *progressive* (well-distributed for any
// number of samples, no need to know the total up front).
const PLASTIC = 1.32471795724474602596;

fn r2_sequence(i: u32) -> vec2<f32> {
    let a1 = 1.0 / PLASTIC;
    let a2 = 1.0 / (PLASTIC * PLASTIC);
    return fract(vec2<f32>(0.5 + a1 * f32(i), 0.5 + a2 * f32(i)));
}

// The sub-pixel offset for sample `index`, in [-0.5, 0.5). Each pixel gets the
// same R2 sequence shifted by a stable per-pixel offset (Cranley-Patterson
// rotation) — a toroidal shift keeps the sequence low-discrepancy *and*
// decorrelates neighboring pixels, so there's no visible structured pattern.
fn pixel_jitter(pixel_index: u32, index: u32) -> vec2<f32> {
    var seed = init_rng(pixel_index, 0u); // stable per pixel (no frame in the seed)
    let rotation = vec2<f32>(rand_f32(&seed), rand_f32(&seed));
    return fract(r2_sequence(index) + rotation) - 0.5;
}

fn near_zero(v: vec3<f32>) -> bool {
    return abs(v.x) < EPSILON && abs(v.y) < EPSILON && abs(v.z) < EPSILON;
}

const MAT_LAMBERTIAN = 0u;
const MAT_METAL = 1u;
const MAT_DIELECTRIC = 2u;
const MAT_DIFFUSE_LIGHT = 3u;
const MAT_ISOTROPIC = 4u;

 const TEX_SOLID: u32 = 0u;
 const TEX_CHECKER: u32 = 1u;
 const TEX_IMAGE: u32 = 2u;
 const TEX_NOISE: u32 = 3u;

const PRIM_SPHERE = 0u;
const PRIM_QUAD = 1u;

struct Material {
    albedo: vec3<f32>,
    kind: u32,
    fuzz: f32,
    ior: f32,
    tex_id: i32,
}

struct Texture {
    color0: vec3<f32>,
    kind: u32,
    color1: vec3<f32>,
    scale: f32,
}

struct Sphere {
    center0: vec3<f32>,
    radius: f32,
    center1: vec3<f32>,
    material_id: u32,
    transform_id: i32,
}

struct Quad {
    q: vec3<f32>,
    u: vec3<f32>,
    v: vec3<f32>,
    transform_id: i32,
    w: vec3<f32>,
    material_id: u32,
    normal: vec3<f32>,
    d: f32,
}

struct BvhNode {
    aabb_min: vec3<f32>,
    left: u32,
    aabb_max: vec3<f32>,
    right: u32,
    count: u32,
}

struct PrimRef {
    kind: u32,
    index: u32,
}

@group(1) @binding(0) var<storage, read> spheres: array<Sphere>;
@group(1) @binding(1) var<storage, read> materials: array<Material>;
@group(1) @binding(2) var<storage, read> quads: array<Quad>;
@group(1) @binding(3) var<storage, read> nodes: array<BvhNode>;
@group(1) @binding(4) var<storage, read> prim_refs: array<PrimRef>;
@group(1) @binding(5) var tex: texture_2d<f32>;
@group(1) @binding(6) var tex_sampler: sampler;
@group(1) @binding(7) var<storage, read> textures: array<Texture>;
@group(1) @binding(8) var<storage, read> perlin_randvec: array<vec4<f32>>;
@group(1) @binding(9) var<storage, read> perlin_perm: array<u32>;
@group(1) @binding(10) var<storage, read> transforms: array<mat4x4<f32>>;

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
    time: f32,
}

fn ray_at(r: Ray, t: f32) -> vec3<f32> {
    return r.origin + (t * r.dir);
}

fn object_ray(r: Ray, transform_id: i32) -> Ray {
    if transform_id < 0 {
        return r;
    }
    let inv = transforms[transform_id];
    let orig = (inv * vec4(r.origin, 1.0)).xyz;
    let dir = (inv * vec4(r.dir, 0.0)).xyz;
    return Ray(orig, dir, r.time);
}

fn world_normal(n: vec3<f32>, transform_id: i32) -> vec3<f32> {
    if transform_id < 0 {
        return n;
    }
    let inv = transforms[transform_id];
    return normalize((vec4<f32>(n, 0.0) * inv).xyz); //TODO is normalize still necessary
}

struct Hit {
    did_hit: bool,
    t: f32,
    point: vec3<f32>,
    normal: vec3<f32>,
    front_face: bool,
    uv: vec2<f32>,
    material: Material,
}

fn get_sphere_uv(p: vec3<f32>) -> vec2<f32> {
    let theta = acos(clamp(-p.y, -1.0, 1.0));
    let phi = atan2(-p.z, p.x) + PI;

    return vec2<f32>(phi / (2.0 * PI), theta / PI);
}

fn perlin_noise(p: vec3<f32>) -> f32 {
    let floor = floor(p);
    let uvw = p - floor;
    let hermite = uvw * uvw * (3.0 - 2.0 * uvw);
    let ijk = vec3<i32>(floor);

    var accum = 0.0;
    for (var di = 0; di < 2; di++) {
        for (var dj = 0; dj < 2; dj++) {
            for (var dk = 0; dk < 2; dk++) {
                let ix = u32((ijk.x + di) & 255);
                let iy = u32((ijk.y + dj) & 255);
                let iz = u32((ijk.z + dk) & 255);
                let idx = perlin_perm[ix] ^ perlin_perm[256u + iy] ^ perlin_perm[512u + iz];
                let c = perlin_randvec[idx].xyz;

                let f = vec3<f32>(f32(di), f32(dj), f32(dk));
                let weight = uvw - f;
                let interp = (f * hermite + (1.0 - f) * (1.0 - hermite));
                accum += interp.x * interp.y * interp.z * dot(c, weight);
            }
        }
    }
    return accum;
}

fn turbulence(p: vec3<f32>, depth: i32) -> f32 {
    var acc = 0.0;
    var temp_p = p;
    var weight = 1.0;

    for (var i = 0; i < depth; i++) {
        acc += weight * perlin_noise(temp_p);
        weight *= 0.5;
        temp_p *= 2.0;
    }

    return abs(acc);
}

fn texture_value(t: Texture, uv: vec2<f32>, p: vec3<f32>) -> vec3<f32> {
    switch t.kind {
        case TEX_SOLID: {
            return t.color0;
        }
        case TEX_CHECKER: {
            let s = vec3<i32>(floor(t.scale * p));
            let parity = (s.x + s.y + s.z) & 1;
            return select(t.color0, t.color1, parity == 1);
        }
        case TEX_IMAGE: {
            return textureSampleLevel(tex, tex_sampler, vec2<f32>(uv.x, 1.0 - uv.y), 0.0).rgb;
        }
        case TEX_NOISE: {
            let n = 0.5 * (1.0 + sin(t.scale * p.z + 10.0 * turbulence(p, 7)));
            return vec3<f32>(n);
        }
        default: {
            return vec3(1.0, 0.0, 1.0); //Return Magenta if no match
        }
    }
}

fn material_albedo(mat: Material, uv: vec2<f32>, p: vec3<f32>) -> vec3<f32> {
    if mat.tex_id >= 0 {
        return texture_value(textures[mat.tex_id], uv, p);
    }
    return mat.albedo;
}

fn hit_sphere(center: vec3<f32>, radius: f32, r: Ray, tmin: f32, tmax: f32) -> f32 {
    let oc = center - r.origin;
    let a = dot(r.dir, r.dir);
    let h = dot(r.dir, oc);
    let c = dot(oc, oc) - radius * radius;
    let discriminant = h * h - a * c;
    if discriminant < 0.0 {
        return -1.0;
    }
    let sqrt_d = sqrt(discriminant);

    var root = (h - sqrt_d) / a;
    if root <= tmin || root >= tmax {
        root = (h + sqrt_d) / a;
        if root <= tmin || root >= tmax {
            return -1.0;
        }
    }
    return root;
}

fn hit_quad(quad: Quad, r: Ray, tmin: f32, tmax: f32) -> f32 {
    let denom = dot(quad.normal, r.dir);

    if abs(denom) < EPSILON {
        return -1.0;
    }

    let t = (quad.d - dot(quad.normal, r.origin)) / denom;

    if t <= tmin || t >= tmax {
        return -1.0;
    }
    let planar = ray_at(r, t) - quad.q;
    let alpha = dot(quad.w, cross(planar, quad.v));
    let beta = dot(quad.w, cross(quad.u, planar));
    if alpha < 0.0 || alpha > 1.0 || beta < 0.0 || beta > 1.0 {
        return -1.0;
    }

    return t;
}

fn hit_aabb(bb_min: vec3<f32>, bb_max: vec3<f32>, r: Ray, tmin: f32, tmax: f32) -> bool {
    let inv = 1.0 / r.dir;
    let ta = (bb_min - r.origin) * inv;
    let tb = (bb_max - r.origin) * inv;
    let tsmall = min(ta, tb);
    let tbig = max(ta, tb);
    let tnear = max(max(tsmall.x, tsmall.y), max(tsmall.z, tmin));
    let tfar = min(min(tbig.x, tbig.y), min(tbig.z, tmax));
    return tnear < tfar;
}

fn trace(ray: Ray) -> Hit {
    var result: Hit;
    result.did_hit = false;

    if arrayLength(&nodes) == 0u {
        return result;
    }
    var stack: array<u32, 32>; // max depth; ~log2(N), 32 is ample;; is it?
    var sp = 0u;
    stack[sp] = 0u;
    sp += 1;

    while sp > 0 {
        sp -= 1;
        let node = nodes[stack[sp]];

        let closest = select(INF, result.t, result.did_hit);
        if !hit_aabb(node.aabb_min, node.aabb_max, ray, T_MIN, closest) {
            continue;
        }

        if node.count > 0 { // Node count > 0 means leaf
            for (var i = 0u; i < node.count; i++) {
                let prim_ref = prim_refs[node.left + i];
                let cur_t = select(INF, result.t, result.did_hit);

                switch prim_ref.kind {
                    case PRIM_SPHERE: {
                        let s = spheres[prim_ref.index];

                        let obj_ray = object_ray(ray, s.transform_id);
                        let center = mix(s.center0, s.center1, ray.time);
                        let t = hit_sphere(center, s.radius, obj_ray, T_MIN, cur_t);
                        if t > 0.0 {
                            result.did_hit = true;
                            result.t = t;
                            result.point = ray_at(ray, t);
                            let obj_outward = (ray_at(obj_ray, t) - center) / s.radius;
                            let outward = world_normal(obj_outward, s.transform_id);
                            result.front_face = dot(ray.dir, outward) < 0.0;
                            result.normal = select(-outward, outward, result.front_face);
                            result.uv = get_sphere_uv(obj_outward);
                            result.material = materials[s.material_id];
                        }
                    }
                    case PRIM_QUAD: {
                        let quad = quads[prim_ref.index];
                        let obj_ray = object_ray(ray, quad.transform_id);
                        let t = hit_quad(quad, obj_ray, T_MIN, cur_t);
                        if t > 0.0 {
                            result.did_hit = true;
                            result.t = t;
                            result.point = ray_at(ray, t);
                            let w_normal = world_normal(quad.normal, quad.transform_id);
                            result.front_face = dot(ray.dir, w_normal) < 0.0;
                            result.normal = select(-w_normal, w_normal, result.front_face);
                            result.uv = vec2(0.0);
                            result.material = materials[quad.material_id];
                        }
                    }
                    default: {}
                }
            }
        } else {
            // if (sp + 2u <= 32u) { //DO we want to guard against this, better to crash?
            stack[sp] = node.left;
            sp += 1;
            stack[sp] = node.right;
            sp += 1;
            // }
        }
    }

    return result;
}

struct Scatter {
    did_scatter: bool,
    attenuation: vec3<f32>,
    scattered: Ray,
};

fn reflectance(cosine: f32, ri: f32) -> f32 {
    var r0 = (1.0 - ri) / (1.0 + ri);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * pow(1.0 - cosine, 5.0);
}

fn scatter(hit: Hit, ray_in: Ray, state: ptr<function, u32>) -> Scatter {
    var s: Scatter;
    s.did_scatter = false;

    switch hit.material.kind {
        case MAT_LAMBERTIAN: {
            var dir = hit.normal + random_unit_vector(state);
            if near_zero(dir) {
                dir = hit.normal;
            }
            s.scattered = Ray(hit.point, dir, ray_in.time);
            s.attenuation = material_albedo(hit.material, hit.uv, hit.point);
            s.did_scatter = true;
        }
        case MAT_METAL: {
            let reflected = reflect(normalize(ray_in.dir), hit.normal) + hit.material.fuzz * random_unit_vector(state);
            s.scattered = Ray(hit.point, reflected, ray_in.time);
            s.attenuation = material_albedo(hit.material, hit.uv, hit.point);
            s.did_scatter = dot(reflected, hit.normal) > 0.0;
        }
        case MAT_DIELECTRIC: {
            let ri = select(hit.material.ior, 1.0 / hit.material.ior, hit.front_face);
            let unit_dir = normalize(ray_in.dir);
            let cos_theta = min(dot(-unit_dir, hit.normal), 1.0);
            let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

            var dir: vec3<f32>;
            if ri * sin_theta > 1.0 || reflectance(cos_theta, ri) > rand_f32(state) {
                dir = reflect(unit_dir, hit.normal);
            } else {
                dir = refract(unit_dir, hit.normal, ri);
            }
            s.scattered = Ray(hit.point, dir, ray_in.time);
            s.attenuation = vec3(1.0);
            s.did_scatter = true;
        }
        case MAT_ISOTROPIC: {
            s.scattered = Ray(hit.point, random_unit_vector(state), ray_in.time);
            s.attenuation = hit.material.albedo;
            s.did_scatter = true;
        }
        default: {}
    }
    return s;
}

fn emitted(material: Material) -> vec3<f32> {
    if material.kind == MAT_DIFFUSE_LIGHT {
        return material.albedo;
    }
    return vec3(0.0);
}

fn ray_color(initial_ray: Ray, state: ptr<function, u32>) -> vec3<f32> {
    var ray = initial_ray;
    var throughput = vec3(1.0);
    var radiance = vec3(0.0);

    for (var bounce = 0u; bounce < MAX_DEPTH; bounce++) {
        let hit = trace(ray);
        if !hit.did_hit {
            radiance += throughput * camera.background;
            break;
        }
        radiance += throughput * emitted(hit.material);
        let s = scatter(hit, ray, state);
        if !s.did_scatter {
            break;
        }
        throughput *= s.attenuation;
        ray = s.scattered;
    }
    return radiance;
}

// Primary ray for pixel (px, py). The sub-pixel offset uses the low-discrepancy
// sequence (indexed by the global sample number) for fast AA convergence; `time`
// stays white-noise (stratifying the high-dimensional path is much harder — the
// easy, visible win is the 2D pixel jitter).
fn get_ray(px: u32, py: u32, pixel_index: u32, sample_index: u32, state: ptr<function, u32>) -> Ray {
    let offset = pixel_jitter(pixel_index, sample_index);

    // let offset = vec2<f32>(rand_f32(state) - 0.5, rand_f32(state) - 0.5);
    let pixel_sample = camera.pixel00_loc
        + (f32(px) + offset.x) * camera.pixel_delta_u
        + (f32(py) + offset.y) * camera.pixel_delta_v;
    let time = rand_f32(state);
    return Ray(camera.center, pixel_sample - camera.center, time);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dimensions = textureDimensions(output);

    if gid.x >= dimensions.x || gid.y >= dimensions.y {
        return;
    }
    let pixel_index = gid.y * dimensions.x + gid.x;

    var color = vec3(0.0);
    for (var sample = 0u; sample < SAMPLES_PER_FRAME; sample++) {
        let salt = camera.frame_index * SAMPLES_PER_FRAME + sample;
        var state = init_rng(pixel_index, salt);

        let ray = get_ray(gid.x, gid.y, pixel_index, salt, &state);
        color += ray_color(ray, &state);
    }
    color /= f32(SAMPLES_PER_FRAME);

    let prev = select(accum[pixel_index], vec3(0.0), camera.frame_index == 0u);
    let summed = prev + color;
    accum[pixel_index] = vec3(summed);
    let averaged = summed / f32(camera.frame_index + 1);

    textureStore(output, gid.xy, vec4(averaged, 1.0));
}
