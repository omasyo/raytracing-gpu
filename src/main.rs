mod camera;
mod gpu;
mod scene;
mod util;

use std::sync::Arc;

use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use crate::gpu::{GpuContext, renderer::Renderer};

struct State {
    context: GpuContext,
    renderer: Renderer,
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

        let scene = scene::checkered_spheres();

        let renderer = Renderer::new(&context.device, &context.queue, &context.config, scene);

        context.window.request_redraw();
        self.state = Some(State {
            context,
            renderer,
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
            WindowEvent::RedrawRequested => {
                if state.occluded {
                    return;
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
