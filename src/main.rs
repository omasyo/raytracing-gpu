mod camera;
mod gpu;
mod scene;
mod util;

use std::{collections::HashSet, sync::Arc};

use glam::{Vec3, vec3};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::{
    camera::Camera,
    gpu::{GpuContext, Renderer},
};

struct CameraController {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    up: Vec3,
    v_fov: f32,
    focus_dist: f32,
    background: Vec3,
    move_speed: f32,
    look_speed: f32,
}

impl CameraController {
    fn from_camera(c: &Camera) -> Self {
        let forward = (c.look_at - c.look_from).normalize();
        let pitch = forward.y.clamp(-1.0, 1.0).asin();
        let yaw = forward.x.atan2(-forward.z);
        let distance = (c.look_at - c.look_from).length().max(1.0);
        Self {
            position: c.look_from,
            yaw,
            pitch,
            up: c.up,
            v_fov: c.v_fov,
            focus_dist: c.focus_dist,
            background: c.background,
            move_speed: distance * 0.02,
            look_speed: 0.03,
        }
    }

    fn to_camera(&self) -> Camera {
        Camera {
            look_from: self.position,
            look_at: self.position + self.forward(),
            up: self.up,
            v_fov: self.v_fov,
            focus_dist: self.focus_dist,
            background: self.background,
        }
    }

    fn forward(&self) -> Vec3 {
        let cos_pitch = self.pitch.cos();
        vec3(
            cos_pitch * self.yaw.sin(),
            self.pitch.sin(),
            -cos_pitch * self.yaw.cos(),
        )
    }

    fn update(&mut self, keys: &HashSet<KeyCode>) -> bool {
        let mut changed = false;

        if keys.contains(&KeyCode::ArrowLeft) {
            self.yaw -= self.look_speed;
            changed = true;
        }
        if keys.contains(&KeyCode::ArrowRight) {
            self.yaw += self.look_speed;
            changed = true;
        }
        if keys.contains(&KeyCode::ArrowUp) {
            self.pitch += self.look_speed;
            changed = true;
        }
        if keys.contains(&KeyCode::ArrowDown) {
            self.pitch -= self.look_speed;
            changed = true;
        }
        self.pitch = self.pitch.clamp(-1.55, 1.55); // avoid gimbal flip at the poles

        let fwd = self.forward();
        let right = fwd.cross(self.up).normalize();
        let mut delta = Vec3::ZERO;
        if keys.contains(&KeyCode::KeyW) {
            delta += fwd;
        }
        if keys.contains(&KeyCode::KeyS) {
            delta -= fwd;
        }
        if keys.contains(&KeyCode::KeyD) {
            delta += right;
        }
        if keys.contains(&KeyCode::KeyA) {
            delta -= right;
        }
        if keys.contains(&KeyCode::KeyE) || keys.contains(&KeyCode::Space) {
            delta += self.up;
        }
        if keys.contains(&KeyCode::KeyQ) {
            delta -= self.up;
        }
        if delta != Vec3::ZERO {
            self.position += delta.normalize() * self.move_speed;
            changed = true;
        }

        changed
    }
}

struct State {
    context: GpuContext,
    renderer: Renderer,
    controller: CameraController,
    keys: HashSet<KeyCode>,
    occluded: bool,
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("Raytracing wGPU")
                    .with_inner_size(LogicalSize::new(800.0, 450.0)),
            )
            .expect("failed to create window");

        let window = Arc::new(window);

        let context = pollster::block_on(GpuContext::new(window));

        let scene = scene::bouncing_spheres();

        let renderer = Renderer::new(&context.device, &context.queue, &context.config, scene);

        let controller = CameraController::from_camera(renderer.camera());

        context.window.request_redraw();
        self.state = Some(State {
            context,
            renderer,
            controller,
            keys: HashSet::new(),
            occluded: false,
        })
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                state.context.resize(size.width, size.height);
                state
                    .renderer
                    .resize(&state.context.device, &state.context.config);
                state.context.window.request_redraw();
            }
            WindowEvent::Occluded(occluded) => {
                state.occluded = occluded;
                if !occluded {
                    state.context.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                match event.state {
                    ElementState::Pressed => {
                        state.keys.insert(code);
                        if !event.repeat {
                            match code {
                                KeyCode::KeyP => {
                                    state.renderer.save_png(&state.context, "render.png")
                                }
                                KeyCode::Escape => event_loop.exit(),
                                _ => {}
                            }
                        }
                    }
                    ElementState::Released => {
                        state.keys.remove(&code);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if state.occluded {
                    return;
                }
                if state.controller.update(&state.keys) {
                    state.renderer.set_camera(state.controller.to_camera());
                }
                state.renderer.render(&state.context);

                let spp = state.renderer.frame_index();
                if spp.is_power_of_two() || spp % 64 == 0 {
                    state
                        .context
                        .window
                        .set_title(&format!("Raytracing wGPU - {spp} spp"));
                }

                state.context.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::init();

    let event_loop = EventLoop::new().expect("failed to create event loop");

    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}
