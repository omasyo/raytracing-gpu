use crate::util::random_unit_vector;

const POINT_COUNT: usize = 256;

pub struct PerlinData {
    pub rand_vec: Vec<[f32; 4]>,
    pub perm: Vec<u32>,
}

pub fn generate() -> PerlinData {
    let mut rand_vec = Vec::with_capacity(POINT_COUNT);
    for _ in 0..POINT_COUNT {
        let v = random_unit_vector();
        rand_vec.push([v.x, v.y, v.z, 0.0]);
    }

    let mut perm = Vec::with_capacity(POINT_COUNT * 3);
    for _ in 0..3 {
        perm.extend(generate_perm());
    }

    PerlinData { rand_vec, perm }
}

fn generate_perm() -> Vec<u32> {
    let mut p = (0..POINT_COUNT as u32).collect::<Vec<_>>();
    for i in POINT_COUNT..1 {
        let target = rand::random_range(0..=i);
        p.swap(i, target);
    }
    p
}
