//! Inspector overrides for field geometry and material LOD transitions.
use std::any::Any;

use bevy::prelude::*;
use bevy_inspector_egui::{
    egui::{self, Color32, DragValue, Id, RichText, Sense, Stroke, pos2, vec2},
    inspector_egui_impls::{InspectorEguiImpl, InspectorPrimitive},
    reflect_inspector::InspectorUi,
};

use crate::{
    field::{CornField, FieldSpacing},
    material::CornMaterial,
};

pub(crate) fn register(app: &mut App) {
    app.register_type_data::<CornField, InspectorEguiImpl>()
        .register_type_data::<FieldSpacing, InspectorEguiImpl>()
        .register_type_data::<CornMaterial, InspectorEguiImpl>();
}

// Keep the standard reflected editors for fields other than the custom controls.
macro_rules! fields {
    ($value:expr, $ui:expr, $env:expr, $($field:ident),+ $(,)?) => {{
        let mut changed = false;
        $(
            $ui.horizontal(|ui| {
                ui.label(stringify!($field));
                ui.push_id(stringify!($field), |ui| {
                    changed |= $env.ui_for_reflect(&mut $value.$field, ui);
                });
            });
        )+
        changed
    }};
}

impl InspectorPrimitive for CornField {
    fn ui(&mut self, ui: &mut egui::Ui, _: &dyn Any, id: Id, mut env: InspectorUi<'_, '_>) -> bool {
        ui.push_id(id, |ui| {
            let mut generated = matches!(self, CornField::Generated(_));
            let was_generated = generated;
            egui::ComboBox::from_id_salt("field_variant")
                .selected_text(if generated { "Generated" } else { "Manual" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut generated, false, "Manual");
                    ui.selectable_value(&mut generated, true, "Generated");
                });
            let mut changed = generated != was_generated;
            if changed {
                *self = if generated {
                    CornField::Generated(Default::default())
                } else {
                    CornField::default()
                };
            }
            changed |= match self {
                CornField::Manual(instances) => env.ui_for_reflect(instances, ui),
                CornField::Generated(description) => env.ui_for_reflect(description, ui),
            };
            match self.instance_count() {
                Ok(count) => {
                    ui.strong(format!("Total corn stalks: {count}"));
                    if count > u32::MAX as usize {
                        ui.colored_label(
                            ui.visuals().error_fg_color,
                            "Corn Field contains more instances than can fit in a u32.",
                        );
                    }
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error.to_string());
                }
            }
            changed
        })
        .inner
    }

    fn ui_readonly(&self, ui: &mut egui::Ui, options: &dyn Any, id: Id, env: InspectorUi<'_, '_>) {
        ui.add_enabled_ui(false, |ui| {
            InspectorPrimitive::ui(&mut self.clone(), ui, options, id, env);
        });
    }
}

impl InspectorPrimitive for FieldSpacing {
    fn ui(&mut self, ui: &mut egui::Ui, _: &dyn Any, id: Id, mut env: InspectorUi<'_, '_>) -> bool {
        ui.push_id(id, |ui| {
            let mut variant = match self {
                FieldSpacing::Auto(_) => 0,
                FieldSpacing::Hex(_) => 1,
                FieldSpacing::Rect(_) => 2,
            };
            let before = variant;
            egui::ComboBox::from_id_salt("spacing_variant")
                .selected_text(["Auto", "Hex", "Rect"][variant])
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut variant, 0, "Auto");
                    ui.selectable_value(&mut variant, 1, "Hex");
                    ui.selectable_value(&mut variant, 2, "Rect");
                });
            let mut changed = variant != before;
            if changed {
                *self = match variant {
                    0 => {
                        let FieldSpacing::Hex(v) = self.as_hex() else {
                            unreachable!()
                        };
                        FieldSpacing::Auto(v)
                    }
                    1 => self.as_hex(),
                    _ => self.as_rect(),
                };
            }
            changed |= match self {
                FieldSpacing::Auto(radius) | FieldSpacing::Hex(radius) => {
                    env.ui_for_reflect(radius, ui)
                }
                FieldSpacing::Rect(spacing) => env.ui_for_reflect(spacing, ui),
            };
            changed
        })
        .inner
    }

    fn ui_readonly(&self, ui: &mut egui::Ui, options: &dyn Any, id: Id, env: InspectorUi<'_, '_>) {
        ui.add_enabled_ui(false, |ui| {
            let mut spacing = *self;
            InspectorPrimitive::ui(&mut spacing, ui, options, id, env);
        });
    }
}

impl InspectorPrimitive for CornMaterial {
    fn ui(&mut self, ui: &mut egui::Ui, _: &dyn Any, id: Id, mut env: InspectorUi<'_, '_>) -> bool {
        ui.push_id(id, |ui| {
            let mut changed = fields!(self, ui, env, color, max_distance, frustum_culling, debug_lod_colors, debug_instance_colors);
            ui.separator();
            ui.label("LOD cutoffs (world units)");
            changed |= lod_editor(ui, &mut self.lod_distances, self.max_distance);
            ui.small("For N mesh LODs, supply at most N−1 transitions. The last LOD extends to max_distance; missing transitions use max_distance.");
            changed
        }).inner
    }

    fn ui_readonly(&self, ui: &mut egui::Ui, options: &dyn Any, id: Id, env: InspectorUi<'_, '_>) {
        ui.add_enabled_ui(false, |ui| {
            InspectorPrimitive::ui(&mut self.clone(), ui, options, id, env);
        });
    }
}

// A zero-preserving logarithmic axis; f64 keeps large world distances safe.
fn bar_position(distance: f32, maximum: f32, strength: f32) -> f32 {
    let fraction = (f64::from(distance) / f64::from(maximum)).clamp(0.0, 1.0);
    if strength == 0.0 {
        fraction as f32
    } else {
        ((f64::from(strength) * fraction).ln_1p() / f64::from(strength).ln_1p()) as f32
    }
}

fn bar_distance(position: f32, maximum: f32, strength: f32) -> f32 {
    let position = f64::from(position.clamp(0.0, 1.0));
    let fraction = if strength == 0.0 {
        position
    } else {
        (position * f64::from(strength).ln_1p()).exp_m1() / f64::from(strength)
    };
    (fraction * f64::from(maximum)) as f32
}

// Return the dragged cutoff's new index so its identity survives crossings.
fn move_cutoff(distances: &mut Vec<f32>, index: usize, distance: f32) -> usize {
    distances.remove(index);
    let index = distances.partition_point(|value| *value <= distance);
    distances.insert(index, distance);
    index
}

fn debug_lod_color(index: usize) -> Color32 {
    // Same linear RGB palette and cycling as shaders/draw.wesl.
    let colors = [
        [0.1, 0.8, 0.2],
        [0.2, 0.4, 1.0],
        [1.0, 0.8, 0.1],
        [1.0, 0.3, 0.1],
        [0.7, 0.1, 0.9],
        [0.1, 0.9, 0.9],
    ];
    let [r, g, b] = colors[index % colors.len()];
    let color = Srgba::from(LinearRgba::new(r, g, b, 1.0)).to_u8_array();
    Color32::from_rgb(color[0], color[1], color[2])
}

fn lod_editor(ui: &mut egui::Ui, distances: &mut Vec<f32>, max_distance: f32) -> bool {
    let before = distances.clone();
    distances.retain(|v| v.is_finite() && *v > 0.0);
    distances.sort_by(f32::total_cmp);
    // Keep view settings fixed while dragging, independently of material data.
    let range_id = ui.id().with("lod_bar_range");
    let strength_id = ui.id().with("lod_bar_strength");
    let active_id = ui.id().with("lod_bar_active_cutoff");
    let mut range = ui.data_mut(|data| {
        *data.get_temp_mut_or_insert_with(range_id, || {
            distances.iter().copied().fold(100.0_f32, f32::max)
        })
    });
    let mut strength = ui.data_mut(|data| *data.get_temp_mut_or(strength_id, 100.0_f32));
    ui.horizontal_wrapped(|ui| {
        ui.label("Bar maximum");
        ui.add(
            DragValue::new(&mut range)
                .range(0.001..=f32::MAX)
                .speed(1.0),
        );
        if ui.small_button("Fit cutoffs").clicked() {
            range = distances.iter().copied().fold(1.0_f32, f32::max);
        }
        ui.label("Log strength");
        ui.add(
            DragValue::new(&mut strength)
                .range(0.0..=100_000.0)
                .speed(1.0),
        )
        .on_hover_text("0 = linear. Higher values give nearby cutoffs more space.");
    });
    ui.data_mut(|data| {
        data.insert_temp(range_id, range);
        data.insert_temp(strength_id, strength);
    });

    // One persistent interaction owns the drag, even as the sorted index changes.
    let (rect, response) = ui.allocate_exact_size(
        vec2(ui.available_width().max(40.0), 24.0),
        Sense::click_and_drag(),
    );
    let bar = rect.shrink2(vec2(4.0, 0.0));
    let x_for = |distance| bar.left() + bar_position(distance, range, strength) * bar.width();
    let distance_for = |x| bar_distance((x - bar.left()) / bar.width(), range, strength).max(0.001);
    let pointer = response.interact_pointer_pos();
    let nearest_to = |p: egui::Pos2, values: &[f32]| {
        values
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (x_for(**a) - p.x)
                    .abs()
                    .total_cmp(&(x_for(**b) - p.x).abs())
            })
            .filter(|(_, value)| (x_for(**value) - p.x).abs() <= 8.0)
            .map(|(index, _)| index)
    };
    let nearest = ui
        .input(|input| input.pointer.hover_pos())
        .and_then(|p| nearest_to(p, distances));
    if response.double_clicked()
        && let Some(pointer) = pointer
    {
        let value = distance_for(pointer.x);
        let index = distances.partition_point(|distance| *distance <= value);
        distances.insert(index, value);
    } else {
        if response.drag_started() {
            // Select at the press position, before egui's drag threshold movement.
            let selected = ui
                .input(|input| input.pointer.press_origin())
                .and_then(|p| nearest_to(p, distances));
            ui.data_mut(|data| data.insert_temp(active_id, selected));
        }
        if response.dragged()
            && let Some(pointer) = pointer
        {
            let active = ui.data_mut(|data| data.get_temp::<Option<usize>>(active_id).flatten());
            if let Some(index) = active.filter(|index| *index < distances.len()) {
                let index = move_cutoff(distances, index, distance_for(pointer.x));
                ui.data_mut(|data| data.insert_temp(active_id, Some(index)));
            }
        }
    }
    if !response.dragged() {
        ui.data_mut(|data| data.remove::<Option<usize>>(active_id));
    }
    let active = ui.data_mut(|data| data.get_temp::<Option<usize>>(active_id).flatten());
    let painter = ui.painter();
    let mut left = bar.left();
    for index in 0..=distances.len() {
        let right = distances
            .get(index)
            .map_or(bar.right(), |distance| x_for(*distance));
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(left, bar.top()), pos2(right, bar.bottom())),
            0.0,
            debug_lod_color(index),
        );
        left = right;
    }
    if max_distance.is_finite() && max_distance > 0. {
        let x = x_for(max_distance);
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(x, bar.top()), bar.right_bottom()),
            0.,
            Color32::BLACK,
        );
        painter.line_segment(
            [pos2(x, bar.top()), pos2(x, bar.bottom())],
            Stroke::new(2_f32, Color32::WHITE),
        );
    }
    for (index, distance) in distances.iter().enumerate() {
        let x = x_for(*distance);
        let highlighted = active == Some(index) || (response.hovered() && nearest == Some(index));
        painter.line_segment(
            [pos2(x, bar.top()), pos2(x, bar.bottom())],
            Stroke::new(
                if highlighted { 3.0_f32 } else { 2.0_f32 },
                if highlighted {
                    Color32::WHITE
                } else {
                    Color32::BLACK
                },
            ),
        );
    }
    if nearest.is_some() || active.is_some() {
        response
            .clone()
            .on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    }
    response.on_hover_text("Drag a cutoff to move it. Double-click to add a cutoff.");
    ui.horizontal(|ui| {
        ui.small("0");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.small(format!("{range:.1}"));
        });
    });

    let mut remove = None;
    ui.horizontal_wrapped(|ui| {
        for (index, distance) in distances.iter_mut().enumerate() {
            // Wrap whole groups so each input stays beside its label and button.
            ui.push_id(index, |ui| {
                ui.allocate_ui_with_layout(
                    vec2(130.0, ui.spacing().interact_size.y),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(index.to_string());
                        ui.add(DragValue::new(distance).range(0.001..=f32::MAX).speed(0.1));
                        if ui
                            .add(
                                egui::Button::new(RichText::new("X").color(Color32::WHITE))
                                    .fill(Color32::from_rgb(180, 30, 40))
                                    .min_size(vec2(16.0, 16.0)),
                            )
                            .on_hover_text("Delete cutoff")
                            .clicked()
                        {
                            remove = Some(index);
                        }
                    },
                )
            });
        }
        if ui.small_button("+ Add LOD").clicked() {
            let next = (distances.last().copied().unwrap_or(10.0) * 2.0).min(f32::MAX);
            distances.push(next);
            ui.data_mut(|data| data.insert_temp(range_id, range.max(next)));
        }
    });
    if let Some(index) = remove {
        distances.remove(index);
    }
    distances.sort_by(f32::total_cmp);
    *distances != before
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_scale_round_trips_including_zero_and_large_distances() {
        for maximum in [1.0, 1000.0, f32::MAX] {
            for strength in [0.0, 0.01, 100.0, 100_000.0] {
                for fraction in [0.0, 0.001, 0.1, 0.5, 1.0] {
                    let distance = maximum * fraction;
                    let restored =
                        bar_distance(bar_position(distance, maximum, strength), maximum, strength);
                    assert!((restored / maximum - fraction).abs() < 0.00001);
                }
            }
        }
        assert!(bar_position(10.0, 1000.0, 100.0) > bar_position(10.0, 1000.0, 0.0));
    }

    #[test]
    fn dragged_cutoff_keeps_identity_when_crossing_multiple_neighbors() {
        let mut distances = vec![5.0, 10.0, 20.0, 100.0];
        let index = move_cutoff(&mut distances, 0, 30.0);
        assert_eq!(index, 2);
        assert_eq!(distances, [10.0, 20.0, 30.0, 100.0]);
        let index = move_cutoff(&mut distances, index, 1.0);
        assert_eq!(index, 0);
        assert_eq!(distances, [1.0, 10.0, 20.0, 100.0]);
    }
}
