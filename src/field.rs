//! Main-world API and deterministic stage-one reference algorithms.
use crate::{CornFieldError, algorithms::GenerationGrid, data::CornData, resource_allocator::{CornBufferDesc, CornResourceAllocator, CornResourceId}};
use bevy::{
    camera::visibility::{VisibilityClass, add_visibility_class}, 
    ecs::{lifecycle::HookContext, world::DeferredWorld}, prelude::*, 
    render::{Extract, RenderApp, render_resource::BufferUsages, sync_component::{SyncComponent, SyncComponentPlugin}, sync_world::RenderEntity}
};

/// Corn Field Description Component
/// - Describes how instances are positioned
#[derive(Debug, Clone, PartialEq, Component, Reflect)]
#[reflect(Component)] 
#[component(on_add = add_visibility_class::<CornField>)]
#[require(Transform, Visibility, VisibilityClass)]
pub enum CornField {
    /// Manually Specified Corn Instances
    Manual(Vec<CornData>),
    /// Auto Generated Corn Instances
    Generated(FieldDesc),
}
impl Default for CornField {
    fn default() -> Self {
        Self::Manual(vec![])
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub struct FieldDesc {
    /// Distance from center to sides. Half of width and length;
    pub half_extents: Vec2,
    /// Offset from entity location to use as the center of the corn field
    pub center: Vec3,
    /// Distance between corn stalks, must match pipeline layout. Must be >0.0, infinity means single corn stalk on a dimension.
    pub spacing: FieldSpacing,
    /// Fraction of spacing used for independent X/Z position jitter (0..=1).
    pub jitter: f32,
    /// Range of vertical scaling for the corn
    pub scale_range: Vec2,
    /// Seed used for instance generation
    pub seed: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing {
    /// Treated as Hex(v), or Rect(Vec2(v, v)) depending on the pipeline
    Auto(f32),
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2),
}
impl Default for FieldSpacing {
    fn default() -> Self {
        Self::Auto(f32::INFINITY)
    }
}
impl FieldSpacing {
    pub fn as_rect(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Rect(*spacing),
            Self::Hex(radius) | Self::Auto(radius) => Self::Rect(Vec2::splat(*radius)),
        }
    }
    pub fn as_hex(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Hex(spacing.element_sum() * 0.5),
            Self::Hex(radius) | Self::Auto(radius) => Self::Hex(*radius),
        }
    }
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Auto(radius) | Self::Hex(radius) => *radius > 0.0,
            Self::Rect(Vec2 { x, y }) => *x > 0.0 && *y > 0.0,
        }
    }
}
impl CornField {
    pub fn instance_count(&self) -> Result<usize, CornFieldError> {
        match self {
            Self::Manual(instances) => {
                let count = instances.len();
                if count > u32::MAX as usize {
                    return Err(CornFieldError::CountOverflow);
                }
                Ok(count)
            }
            Self::Generated(desc) => GenerationGrid::new(
                desc,
                if matches!(desc.spacing, FieldSpacing::Hex(_)) {
                    &crate::pipeline::CornLayout::Hexagonal
                } else {
                    &crate::pipeline::CornLayout::Rectangular
                },
            ).map(|grid| grid.count as usize),
        }
    }
}
impl Default for FieldDesc {
    fn default() -> Self {
        Self {
            half_extents: Vec2::ZERO,
            center: Vec3::ZERO,
            spacing: FieldSpacing::default(),
            jitter: 0.,
            scale_range: Vec2::ONE,
            seed: 0,
        }
    }
}

#[derive(Debug, Component)]
#[component(on_discard=RenderCornField::unload)]
pub enum RenderCornField{
    Manual(CornResourceId),
    Generated(FieldDesc)
}
impl RenderCornField{
    fn unload<'w>(mut world: DeferredWorld<'w>, HookContext{entity, ..}: HookContext) {
        let Some(Self::Manual(buffer)) = world.entity(entity).get::<Self>() else {return;};
        let buffer = *buffer;
        let mut allocator = world.resource_mut::<CornResourceAllocator>();
        allocator.deallocate_buffer(&buffer);
    }
}

impl SyncComponent for CornField{
    type Target = RenderCornField;
}
pub fn extract_corn_fields(
    mut commands: Commands,
    query: Extract<Query<(RenderEntity, &CornField), Changed<CornField>>>,
    mut prev: Query<&mut RenderCornField>,
    mut allocator: ResMut<CornResourceAllocator>,
    prev_length: Local<usize>
) {
    let mut values = Vec::with_capacity(*prev_length);
    for (entity, field) in &query {
        match field{
            CornField::Manual(data) => {
                if let Ok(RenderCornField::Manual(buffer)) = prev.get(entity) {
                    allocator.update_buffer_data(buffer, Box::new(data.clone()));
                    prev.get_mut(entity).unwrap().set_changed();
                } else {
                    let buffer = allocator.allocate_buffer(CornBufferDesc::Data { 
                        label: Some("Corn Field Manual Instance Data Buffer"), 
                        data: Box::new(data.clone()),
                        usage: BufferUsages::VERTEX | BufferUsages::STORAGE | BufferUsages::COPY_SRC
                    });
                    values.push((entity, RenderCornField::Manual(buffer)));
                }
            },
            CornField::Generated(desc) => {
                values.push((entity, RenderCornField::Generated(desc.clone())));
            }
        }
    }
    commands.try_insert_batch(values);
}

pub fn instal(app: &mut App){
    app
        .register_type::<CornField>()
        .add_plugins(SyncComponentPlugin::<CornField>::default())
    .sub_app_mut(RenderApp)
        .add_systems(ExtractSchedule, extract_corn_fields);
}

