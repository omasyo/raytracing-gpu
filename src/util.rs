use glam::Vec3;

pub fn random_vector() -> Vec3 {
    Vec3 {
        x: rand::random::<f32>(),
        y: rand::random::<f32>(),
        z: rand::random::<f32>(),
    }
}

pub fn random_vector_range(min: f32, max: f32) -> Vec3 {
    Vec3 {
        x: rand::random_range(min..=max),
        y: rand::random_range(min..=max),
        z: rand::random_range(min..=max),
    }
}

pub fn random_unit_vector() -> Vec3 {
    loop {
        let p = random_vector_range(-1.0, 1.0);
        let len_sq = p.length_squared();
        if (f32::EPSILON..=1.0).contains(&len_sq) {
            return p / len_sq.sqrt();
        }
    }
}
