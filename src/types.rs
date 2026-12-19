use bytemuck::{Pod, Zeroable};

pub const MAX_RBCS: u32 = 10_000;
pub const MAX_PLASMA: u32 = 6_144;
pub const MAX_FLOW_PARCELS: u32 = 48_000;
pub const INVALID_ID: u32 = 0xFFFF_FFFF;

pub const GRID_W: u32 = 128;
pub const GRID_H: u32 = 80;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 32;

// Real 2D Incompressible Navier-Stokes Eulerian Grid (512 x 320 x 2 layers: Main Circuit + Back Pulmonary Overpass)
pub const FLUID_W: u32 = 512;
pub const FLUID_H: u32 = 320;
pub const FLUID_CELLS_PER_LAYER: u32 = FLUID_W * FLUID_H;
pub const FLUID_TOTAL_CELLS: u32 = FLUID_CELLS_PER_LAYER * 2;

// Real human erythrocyte & microscope slide dimensions (micrometers)
pub const RBC_RADIUS_UM: f32 = 3.91;
pub const SLIDE_W_UM: f32 = 800.0;
pub const SLIDE_H_UM: f32 = 500.0;
pub const SLIDE_DEPTH_UM: f32 = 16.0;

// Full widescreen closed-loop circulatory canvas (340 x 210 mm, true-scale 120 mm human heart in center!)
pub const HEART_WORLD_W_MM: f32 = 340.0;
pub const HEART_WORLD_H_MM: f32 = 210.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum SimMode {
    StillSlide = 0,
    HeartCirculatory = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Rbc3D {
    pub pos_r: [f32; 4],
    pub vel_o2: [f32; 4],
    pub axis_atp: [f32; 4],
    pub omega_ph: [f32; 4],
    pub deform: [f32; 4],
    pub indent: [f32; 4],
    pub traits: [f32; 4],
    pub state: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Plasma3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub vel: [f32; 2],
    pub kind: u32,
    pub phase: f32,
}

/// Passive Lagrangian blood streamline tracer advected by the REAL 2D Navier-Stokes velocity field!
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FlowParcel {
    pub pos_mm: [f32; 2],
    pub vel_mm_s: [f32; 2],
    pub prev_mm: [f32; 2],
    pub age_seed: f32,
    pub layer_flag: f32, // 0.0 = Main Circuit (Layer 0), 1.0 = Back Pulmonary Overpass (Layer 1)
}

/// Live Fluid-Structure Interaction (FSI) state for all 4 heart valves driven by real Navier-Stokes pressures!
/// Order: 0 = Tricuspid, 1 = Pulmonary, 2 = Mitral, 3 = Aortic
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct ValveState {
    pub open_frac: [f32; 4],  // 0.0 = sealed shut (coapted dome), 1.0 = fully open into flow
    pub open_vel: [f32; 4],   // angular opening velocity (1/s)
    pub delta_p: [f32; 4],    // real Navier-Stokes pressure difference across valve (mmHg-scaled)
    pub chamber_p: [f32; 4],  // live fluid pressures: [P_LV, P_Ao, P_RV, P_PA] (mmHg)
}

impl Default for ValveState {
    fn default() -> Self {
        Self {
            open_frac: [0.05, 0.85, 0.05, 0.85],
            open_vel: [0.0; 4],
            delta_p: [0.0; 4],
            chamber_p: [115.0, 110.0, 24.0, 22.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SimParams {
    pub world_w: f32,
    pub world_h: f32,
    pub world_depth: f32,
    pub dt: f32,

    pub ambient_o2: f32,
    pub brownian_temp: f32,
    pub heart_bpm: f32,
    pub heart_phase: f32,

    pub time: f32,
    pub rbc_count: u32,
    pub plasma_count: u32,
    pub parcel_count: u32,

    pub tick: u32,
    pub sim_mode: u32,
    pub selected_rbc: u32,
    pub brush_mode: u32,

    pub brush_pos_um: [f32; 2],
    pub brush_vel_um: [f32; 2],

    pub brush_rad_um: f32,
    pub fluid_dx_mm: f32,
    pub pressure_iter: u32,
    pub _pad0: u32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_w: SLIDE_W_UM,
            world_h: SLIDE_H_UM,
            world_depth: SLIDE_DEPTH_UM,
            dt: 1.0 / 120.0,
            ambient_o2: 0.96,
            brownian_temp: 1.0,
            heart_bpm: 72.0,
            heart_phase: 0.24,
            time: 0.0,
            rbc_count: MAX_RBCS,
            plasma_count: MAX_PLASMA,
            parcel_count: MAX_FLOW_PARCELS,
            tick: 0,
            sim_mode: SimMode::HeartCirculatory as u32,
            selected_rbc: INVALID_ID,
            brush_mode: 0,
            brush_pos_um: [0.0; 2],
            brush_vel_um: [0.0; 2],
            brush_rad_um: 36.0,
            fluid_dx_mm: HEART_WORLD_W_MM / FLUID_W as f32,
            pressure_iter: 0,
            _pad0: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniforms {
    pub cam_um: [f32; 2],
    pub viewport: [f32; 2],
    pub heart_cam_mm: [f32; 2],
    pub world_size_um: [f32; 2],

    pub px_per_um: f32,
    pub px_per_mm: f32,
    pub world_depth_um: f32,
    pub focus_z_um: f32,

    pub dof_strength: f32,
    pub time: f32,
    pub optics_mode: u32, // Still Slide: 0=Brightfield, 1=Phase, 2=Darkfield
    pub sim_mode: u32,    // 0=StillSlide, 1=HeartCirculatory

    pub heart_phase: f32,
    pub heart_bpm: f32,
    pub selected_rbc: u32,
    pub fluid_viz_mode: u32, // Circulatory: 0=Natural Blood, 1=Velocity PIV, 2=Pressure Field

    pub brush_pos_x: f32,
    pub brush_pos_y: f32,
    pub brush_rad_um: f32,
    pub brush_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,
    pub sum_o2_x1000: u32,
    pub max_flow_mm_s: u32,
    pub sum_flow_mm_s: u32,
    pub moving_parcels: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct SimStats {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,
    pub mean_o2_pct: f32,
    pub max_flow_cm_s: f32,
    pub mean_flow_cm_s: f32,
    pub valves: ValveState,
}
