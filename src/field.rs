//! Main-world API and deterministic stage-one reference algorithms.
use crate::{CornFieldError, algorithms::GenerationGrid, data::{CornData, GenerationUniform}, resource_allocator::{CornBufferDesc, CornResourceAllocator, CornResourceId}};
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
            Self::Generated(desc) => GenerationGrid::new(desc).map(|grid| grid.count as usize),
        }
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
impl FieldDesc {
    pub fn is_valid(&self) -> bool{
        self.spacing.is_valid() &&
        self.half_extents.is_finite() &&
        self.center.is_finite() &&
        self.jitter.is_finite() && 
        self.scale_range.is_finite()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing {
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2),
}
impl Default for FieldSpacing {
    fn default() -> Self {
        Self::Hex(f32::INFINITY)
    }
}
impl FieldSpacing {
    pub fn as_rect(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Rect(*spacing),
            Self::Hex(radius) => Self::Rect(Vec2::splat(*radius)),
        }
    }
    pub fn as_hex(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Hex(spacing.element_sum() * 0.5),
            Self::Hex(radius) => Self::Hex(*radius),
        }
    }
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Hex(radius) => !radius.is_nan() && *radius != 0.0,
            Self::Rect(Vec2 { x, y }) => !x.is_nan() && *x != 0.0 && !y.is_nan() && *y != 0.0,
        }
    }
    pub fn to_vec2(&self) -> Vec2{
        match self{
            Self::Hex(r) => Vec2::splat(*r),
            Self::Rect(v) => *v
        }
    }
}

#[derive(Debug, Component)]
#[component(on_discard=RenderCornField::unload)]
pub enum RenderCornField{
    Manual(CornResourceId),
    Generated{
        desc: FieldDesc,
        buffer: CornResourceId
    }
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
        match (field, prev.get_mut(entity).map(|f| f.into_inner())){
            (CornField::Manual(data), Ok(RenderCornField::Manual(buffer))) => {
                allocator.update_buffer_data(buffer, Box::new(data.clone()));
            },
            (CornField::Generated(new_desc), Ok(RenderCornField::Generated { desc, buffer })) => {
                allocator.update_buffer_data(buffer, Box::new([GenerationUniform::new(new_desc)]));
                *desc = *new_desc;
            },
            (CornField::Manual(data), _) => {
                let buffer = allocator.allocate_buffer(CornBufferDesc::Data { 
                    label: Some("Corn Field Manual Instance Data Buffer"), 
                    data: Box::new(data.clone()),
                    usage: BufferUsages::VERTEX | BufferUsages::STORAGE | BufferUsages::COPY_DST
                });
                values.push((entity, RenderCornField::Manual(buffer)));
            },
            (CornField::Generated(desc), _) => {
                let buffer = allocator.allocate_buffer(CornBufferDesc::Data { 
                    label: Some("Corn Field Generation Uniform Buffer"), 
                    data: Box::new([GenerationUniform::new(desc)]),
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_SRC | BufferUsages::COPY_DST
                });
                values.push((entity, RenderCornField::Generated { desc: desc.clone(), buffer }));
            }
        }
    }
    commands.try_insert_batch(values);
}

pub fn install(app: &mut App){
    app
        .register_type::<CornField>()
        .add_plugins(SyncComponentPlugin::<CornField>::default())
    .sub_app_mut(RenderApp)
        .add_systems(ExtractSchedule, extract_corn_fields);
}

