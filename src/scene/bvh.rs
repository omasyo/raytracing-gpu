use glam::{Mat4, Vec3};

use crate::scene::gpu_types::{GpuBvhNode, GpuPrimRef, GpuQuad, GpuSphere, PRIM_QUAD, PRIM_SPHERE};

const MAX_LEAF: usize = 4;

#[derive(Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn from_sphere(center: Vec3, radius: f32, transform: Option<Mat4>) -> Self {
        let center = transform.map_or(center, |m| m.transform_point3(center));
        let r = Vec3::splat(radius.abs());
        Self {
            min: center - r,
            max: center + r,
        }
    }

    fn from_quad(q: Vec3, u: Vec3, v: Vec3, transform: Option<Mat4>) -> Self {
        let transform = |p| transform.map_or(p, |m| m.transform_point3(p));

        let c0 = transform(q);
        let c1 = transform(q + u);
        let c2 = transform(q + v);
        let c3 = transform(q + u + v);
        let min = c0.min(c1).min(c2).min(c3);
        let max = c0.max(c1).max(c2).max(c3);
        let mut bounding_box = Self { min, max };
        bounding_box.pad();
        bounding_box
    }

    fn pad(&mut self) {
        const DELTA: f32 = 1e-4;
        for axis in 0..3 {
            if self.max[axis] - self.min[axis] < DELTA {
                self.min[axis] -= DELTA * 0.5;
                self.max[axis] += DELTA * 0.5;
            }
        }
    }

    fn centroid(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    fn longest_axis(&self) -> usize {
        let dist = self.max - self.min;
        if dist.x >= dist.y && dist.x >= dist.z {
            0
        } else if dist.y >= dist.z {
            1
        } else {
            2
        }
    }
}

struct PrimRef {
    kind: u32,
    index: u32,
    bbox: Aabb,
    centroid: Vec3,
}

pub fn build(
    spheres: &[GpuSphere],
    quads: &[GpuQuad],
    transforms: &[Mat4],
) -> (Vec<GpuBvhNode>, Vec<GpuPrimRef>) {
    let get_transform = |id: i32| -> Option<Mat4> {
        if id >= 0 {
            Some(transforms[id as usize])
        } else {
            None
        }
    };
    let mut refs = Vec::with_capacity(spheres.len() + quads.len());

    for (i, s) in spheres.iter().enumerate() {
        let transform_fwd = get_transform(s.transform_id);
        let a = Aabb::from_sphere(Vec3::from_array(s.center0), s.radius, transform_fwd);
        let b = Aabb::from_sphere(Vec3::from_array(s.center1), s.radius, transform_fwd);
        let bbox = a.union(&b);

        refs.push(PrimRef {
            kind: PRIM_SPHERE,
            index: i as u32,
            bbox,
            centroid: bbox.centroid(),
        });
    }
    for (i, q) in quads.iter().enumerate() {
        let bbox = Aabb::from_quad(
            Vec3::from_array(q.q),
            Vec3::from_array(q.u),
            Vec3::from_array(q.v),
            get_transform(q.transform_id),
        );
        refs.push(PrimRef {
            kind: PRIM_QUAD,
            index: i as u32,
            bbox,
            centroid: bbox.centroid(),
        });
    }

    if refs.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut nodes = Vec::new();

    let count = refs.len();
    build_recursive(&mut refs, 0, count, &mut nodes);

    let prim_refs = refs
        .iter()
        .map(|r| GpuPrimRef {
            kind: r.kind,
            index: r.index,
        })
        .collect();

    (nodes, prim_refs)
}

fn build_recursive(
    refs: &mut [PrimRef],
    start: usize,
    end: usize,
    nodes: &mut Vec<GpuBvhNode>,
) -> u32 {
    let node_idx = nodes.len();
    nodes.push(GpuBvhNode::default());

    let mut bbox = Aabb::EMPTY;
    for r in &refs[start..end] {
        bbox = Aabb::union(&bbox, &r.bbox);
    }

    let n = end - start;
    if n <= MAX_LEAF {
        nodes[node_idx] = GpuBvhNode {
            aabb_min: bbox.min.to_array(),
            left: start as u32,
            aabb_max: bbox.max.to_array(),
            right: 0,
            count: n as u32,
            _pad: [0; 3],
        };
        return node_idx as u32;
    }

    let axis = bbox.longest_axis();
    refs[start..end].sort_by(|a, b| {
        a.centroid[axis]
            .partial_cmp(&b.centroid[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = (start + end) / 2;

    let left = build_recursive(refs, start, mid, nodes);
    let right = build_recursive(refs, mid, end, nodes);

    nodes[node_idx] = GpuBvhNode {
        aabb_min: bbox.min.to_array(),
        left,
        aabb_max: bbox.max.to_array(),
        right,
        count: 0, // Not a leaf node
        _pad: [0; 3],
    };
    node_idx as u32
}
