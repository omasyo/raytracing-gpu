use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub struct Camera {
    pub look_from: Vec3,
    pub look_at: Vec3,
    pub up: Vec3,
    pub v_fov: f32,
    pub focus_dist: f32,
    pub background: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    pub pixel00_loc: [f32; 3],
    _pad0: f32,
    pub pixel_delta_u: [f32; 3],
    _pad1: f32,
    pub pixel_delta_v: [f32; 3],
    _pad2: f32,
    pub center: [f32; 3],
    _pad3: f32,
    pub background: [f32; 3],
    pub frame_index: u32,
}

impl Camera {
    pub fn uniform(&self, width: u32, height: u32, frame_index: u32) -> CameraUniform {
        let image_width = width.max(1) as f32;
        let image_height = height.max(1) as f32;

        let center = self.look_from;

        let theta = self.v_fov.to_radians();
        let h = (theta / 2.0).tan();
        let viewport_height = 2.0 * h * self.focus_dist;
        let viewport_width = viewport_height * (image_width / image_height);

        let w = (self.look_from - self.look_at).normalize();
        let u = self.up.cross(w).normalize();
        let v = w.cross(u);

        let viewport_u = viewport_width * u;
        let viewport_v = viewport_height * -v;

        let pixel_delta_u = viewport_u / image_width;
        let pixel_delta_v = viewport_v / image_height;

        let viewport_upper_left =
            center - (self.focus_dist * w) - (viewport_u / 2.0) - (viewport_v / 2.0);
        let pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        CameraUniform {
            pixel00_loc: pixel00_loc.to_array(),
            _pad0: 0.0,
            pixel_delta_u: pixel_delta_u.to_array(),
            _pad1: 0.0,
            pixel_delta_v: pixel_delta_v.to_array(),
            _pad2: 0.0,
            center: center.to_array(),
            _pad3: 0.0,
            background: self.background.to_array(),
            frame_index,
        }
    }
}
