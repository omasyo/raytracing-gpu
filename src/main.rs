mod camera;
mod gpu;

use std::sync::Arc;

use glam::vec3;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use crate::{
    camera::Camera,
    gpu::{GpuContext, renderer::Renderer},
};

struct State {
    context: GpuContext,
    renderer: Renderer,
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
            .create_window(Window::default_attributes().with_title("Raytracing wGPU"))
            .expect("failed to create window");

        let window = Arc::new(window);

        let context = pollster::block_on(GpuContext::new(window));

        let camera = Camera {
            look_from: vec3(0.0, 0.0, 0.0),
            look_at: vec3(0.0, 0.0, -1.0),
            up: vec3(0.0, 1.0, 0.0),
            v_fov: 90.0,
            focus_dist: 1.0,
            background: vec3(0.5, 0.7, 1.0),
        };

        let renderer = Renderer::new(&context.device, &context.config, camera);

        context.window.request_redraw();
        self.state = Some(State { context, renderer })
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
            WindowEvent::RedrawRequested => {
                state.renderer.render(&state.context);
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
