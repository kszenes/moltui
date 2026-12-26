"""Render scenes on the GPU with wgpu, an optional dependency.

Draws the same picture as `image_renderer.render_scene`, with the same screen-space
formulas, but fast enough to show a sharp image on every frame.
"""

from __future__ import annotations

import numpy as np
import wgpu

from .elements import Molecule
from .image_renderer import _VIEW_TO_CAMERA, ImageRenderer, _split_lobes
from .isosurface import IsosurfaceMesh

# Overlapping lobes go to separate layers, so that they can be blended by depth. More
# lobes than this on top of each other are rare; the extra ones share the last layer.
_MAX_LAYERS = 8
_MIN_DEPTH = 0.1  # anything closer to the camera is not drawn

_SHADER = """
struct Scene {
    light: vec4f,
    half: vec4f,
    background: vec4f,
    // ambient, diffuse, specular, shininess
    lighting: vec4f,
    size: vec2f,
    // nearest depth and depth range
    depth: vec2f,
    bond_radius: f32,
    opacity: f32,
    samples: u32,
    layers: u32,
}
@group(0) @binding(0) var<uniform> scene: Scene;

// Positions are (x, y) in pixels with y down, and depth in Angstrom.
fn clip(position: vec3f) -> vec4f {
    let ndc = (position.xy + 0.5) / scene.size * 2.0 - 1.0;
    return vec4f(ndc.x, -ndc.y, depth(position.z), 1.0);
}
fn depth(z: f32) -> f32 { return (z - scene.depth.x) / scene.depth.y; }
fn corner(index: u32) -> vec2f { return vec2f(f32(index & 1u), f32(index >> 1u)); }
fn shade(color: vec3f, normal: vec3f) -> vec4f {
    let diffuse = max(0.0, dot(normal, scene.light.xyz)) * scene.lighting.y;
    let shine = pow(max(0.0, dot(normal, scene.half.xyz)), scene.lighting.w) * scene.lighting.z;
    return vec4f(min(vec3f(1.0), color * min(1.0, scene.lighting.x + diffuse) + shine), 1.0);
}

struct Fragment {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

struct Sphere {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) center: vec3f,
    @location(1) @interpolate(flat) radii: vec2f,
    @location(2) @interpolate(flat) color: vec3f,
}
@vertex fn sphere_vertex(
    @builtin(vertex_index) index: u32,
    @location(0) center: vec3f,
    @location(1) radii: vec2f,  // in pixels and in Angstrom
    @location(2) color: vec3f,
) -> Sphere {
    let offset = (corner(index) * 2.0 - 1.0) * (radii.x + 1.0);
    return Sphere(clip(center + vec3f(offset, 0.0)), center, radii, color);
}
@fragment fn sphere_fragment(in: Sphere) -> Fragment {
    let d = (in.position.xy - 0.5 - in.center.xy) / in.radii.x;
    let squared = dot(d, d);
    if (squared > 1.0) { discard; }
    let height = sqrt(1.0 - squared);
    let color = shade(in.color, vec3f(d.x, -d.y, -height));
    return Fragment(color, depth(in.center.z - in.radii.y * height));
}

struct Stick {
    @builtin(position) position: vec4f,
    // Along the axis from 0 to 1, and across it from -1 to 1
    @location(0) place: vec2f,
    @location(1) z: f32,
    @location(2) @interpolate(flat) across: vec2f,
    @location(3) @interpolate(flat) color1: vec3f,
    @location(4) @interpolate(flat) color2: vec3f,
}
@vertex fn stick_vertex(
    @builtin(vertex_index) index: u32,
    @location(0) start: vec3f,
    @location(1) end: vec3f,
    @location(2) half_width: f32,
    @location(3) color1: vec3f,
    @location(4) color2: vec3f,
) -> Stick {
    let place = vec2f(corner(index).x, corner(index).y * 2.0 - 1.0);
    let axis = normalize(end.xy - start.xy);
    let across = vec2f(-axis.y, axis.x);
    let center = mix(start, end, place.x);
    let position = center + vec3f(across * half_width * place.y, 0.0);
    return Stick(clip(position), place, center.z, across, color1, color2);
}
@fragment fn bond_fragment(in: Stick) -> Fragment {
    let height = sqrt(max(0.0, 1.0 - in.place.y * in.place.y));
    let normal = vec3f(in.across.x * in.place.y, -in.across.y * in.place.y, -height);
    let diffuse = max(0.0, dot(normal, scene.light.xyz));
    let intensity = min(1.0, scene.lighting.x + (1.0 - scene.lighting.x) * diffuse);
    let color = select(in.color2, in.color1, in.place.x <= 0.5) * intensity;
    return Fragment(vec4f(color, 1.0), depth(in.z - scene.bond_radius * height));
}
@fragment fn line_fragment(in: Stick) -> Fragment {
    return Fragment(vec4f(in.color1, 1.0), depth(in.z));
}

struct Surface {
    @builtin(position) position: vec4f,
    @location(0) normal: vec3f,
    @location(1) @interpolate(flat) color: vec3f,
}
@vertex fn surface_vertex(
    @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) color: vec3f
) -> Surface {
    return Surface(clip(position), normal, color);
}
@fragment fn surface_fragment(in: Surface) -> @location(0) vec4f {
    // At the rims the normals can tip slightly away from the camera, unlike the surface.
    return shade(in.color, normalize(vec3f(in.normal.xy, min(in.normal.z, -1e-4))));
}

// Blend the isosurface layers over the opaque scene, farthest first, and average the
// samples of each pixel. Colors are multiplied by their opacity until the end.
@group(0) @binding(1) var opaque_color: texture_2d<f32>;
@group(0) @binding(2) var opaque_depth: texture_depth_2d;
@group(0) @binding(3) var layer_color: texture_2d_array<f32>;
@group(0) @binding(4) var layer_depth: texture_depth_2d_array;

@vertex fn screen_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(corner(index) * 4.0 - 1.0, 0.0, 1.0);
}
fn blended(at: vec2u) -> vec4f {
    var color = textureLoad(opaque_color, at, 0);
    var farthest = textureLoad(opaque_depth, at, 0);
    var done = 0u;
    for (var step = 0u; step < scene.layers; step++) {
        var next = -1.0;
        var next_layer = 0u;
        for (var layer = 0u; layer < scene.layers; layer++) {
            let z = textureLoad(layer_depth, at, layer, 0);
            if ((done & (1u << layer)) == 0u && z < farthest && z > next) {
                next = z;
                next_layer = layer;
            }
        }
        if (next < 0.0) { break; }
        done |= 1u << next_layer;
        color = mix(color, textureLoad(layer_color, at, next_layer, 0), scene.opacity);
    }
    return color;
}
@fragment fn screen_fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let first = vec2u(position.xy) * scene.samples;
    var total = vec4f(0.0);
    for (var y = 0u; y < scene.samples; y++) {
        for (var x = 0u; x < scene.samples; x++) { total += blended(first + vec2u(x, y)); }
    }
    let opacity = total.a / f32(scene.samples * scene.samples);
    return vec4f(total.rgb / max(total.a, 1e-6), opacity);
}
"""


def _assign_layers(boxes: np.ndarray) -> np.ndarray:
    """Give lobes whose (left, top, right, bottom) boxes overlap different layers."""
    layers = np.zeros(len(boxes), dtype=int)
    for i, (left, top, right, bottom) in enumerate(boxes):
        others = boxes[:i]
        overlaps = (
            (others[:, 0] <= right)
            & (others[:, 2] >= left)
            & (others[:, 1] <= bottom)
            & (others[:, 3] >= top)
        )
        taken = set(layers[:i][overlaps].tolist())
        layers[i] = next((n for n in range(_MAX_LAYERS) if n not in taken), _MAX_LAYERS - 1)
    return layers


def _dashes(starts: np.ndarray, ends: np.ndarray, on: int, off: int) -> list[np.ndarray]:
    """Split lines into dashes, with lengths in pixels along the axis nearest to each line."""
    dashes = []
    for start, end in zip(starts, ends):
        length = np.abs(end - start)[:2].max()
        begin = np.arange(0, length, on + off)[:, None]
        stop = np.minimum(begin + on, length)
        dashes.append(start + (end - start) * np.stack([begin, stop]) / length)
    return list(np.concatenate(dashes, axis=1))


class GpuRenderer:
    """Holds the GPU device. Raises if there is no usable GPU."""

    def __init__(self) -> None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter.info["adapter_type"] == "CPU":
            raise RuntimeError("only a software renderer is available")
        limit = "max-texture-dimension-2d"
        self._device = adapter.request_device_sync(required_limits={limit: adapter.limits[limit]})
        self._shader = self._device.create_shader_module(code=_SHADER)
        self._spheres = self._pipeline("sphere", "sphere", [3, 2, 3])
        self._bonds = self._pipeline("stick", "bond", [3, 3, 1, 3, 3])
        self._lines = self._pipeline("stick", "line", [3, 3, 1, 3, 3])
        self._surfaces = self._pipeline("surface", "surface", [3, 3, 3], instanced=False)
        self._screen = self._pipeline("screen", "screen", [])
        self._textures: dict[str, wgpu.GPUTexture] = {}
        self._shown_meshes: list[IsosurfaceMesh] = []
        self._lobe_faces: list[np.ndarray] = []

    def _pipeline(
        self, vertex: str, fragment: str, attributes: list[int], instanced: bool = True
    ) -> wgpu.GPURenderPipeline:
        """Pipeline for shapes given as float32 vectors with `attributes` components."""
        formats = {1: "float32", 2: "float32x2", 3: "float32x3"}
        offsets = np.cumsum([0, *attributes]) * 4
        layout = {
            "array_stride": int(offsets[-1]),
            "step_mode": "instance" if instanced else "vertex",
            "attributes": [
                {"format": formats[n], "offset": int(offset), "shader_location": i}
                for i, (n, offset) in enumerate(zip(attributes, offsets))
            ],
        }
        depth = {"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"}
        return self._device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": self._shader,
                "entry_point": f"{vertex}_vertex",
                "buffers": [layout] if attributes else [],
            },
            primitive={
                "topology": "triangle-strip" if instanced else "triangle-list",
                "front_face": "ccw",
                "cull_mode": "none" if instanced else "back",
            },
            depth_stencil=depth if attributes else None,
            fragment={
                "module": self._shader,
                "entry_point": f"{fragment}_fragment",
                "targets": [{"format": "rgba8unorm"}],
            },
        )

    def _texture(self, name: str, size: tuple[int, int, int], format: str) -> wgpu.GPUTexture:
        """Texture to draw into, kept for the next frame of the same size."""
        texture = self._textures.get(name)
        if texture is None or texture.size != size:
            read = "COPY_SRC" if name == "output" else "TEXTURE_BINDING"
            usage = f"RENDER_ATTACHMENT|{read}"
            texture = self._device.create_texture(size=size, format=format, usage=usage)
            self._textures[name] = texture
        return texture

    def _lobes(self, meshes: list[IsosurfaceMesh]) -> list[np.ndarray]:
        """Faces of each connected part, as indices into the vertices of all meshes."""
        shown = self._shown_meshes
        if len(shown) != len(meshes) or any(a is not b for a, b in zip(shown, meshes)):
            starts = np.cumsum([0] + [len(mesh.vertices) for mesh in meshes])
            self._lobe_faces = [
                lobe.faces + start
                for mesh, start in zip(meshes, starts)
                for lobe in _split_lobes(mesh)
            ]
            self._shown_meshes = list(meshes)
        return self._lobe_faces

    def _buffer(self, data: np.ndarray, usage: str) -> wgpu.GPUBuffer:
        return self._device.create_buffer_with_data(data=np.ascontiguousarray(data), usage=usage)

    def render(
        self,
        width: int,
        height: int,
        molecule: Molecule,
        rot: np.ndarray,
        camera_distance: float,
        *,
        bg_color: tuple[int, int, int],
        isosurfaces: list[IsosurfaceMesh] | None,
        ssaa: int,
        pan: tuple[float, float],
        highlighted_atoms: set[int] | None,
        licorice: bool,
        vdw: bool,
        ambient: float,
        diffuse: float,
        specular: float,
        shininess: float,
        atom_scale: float,
        bond_radius: float,
        show_cell: bool,
        cell_line_width: int,
        fov: float | None,
        isosurface_alpha: float,
        cell_dash: tuple[int, int] | None = None,
        transparent_bg: bool = False,
    ) -> np.ndarray:
        """Return (height, width, 4) pixels. See `image_renderer.render_scene`."""
        defaults = ImageRenderer(1, 1)
        w, h = width * ssaa, height * ssaa
        scale = (fov or defaults.fov) * min(w, h) / 2
        lattice = molecule.lattice
        centroid = molecule.center() if lattice is None else 0.5 * lattice.sum(axis=0)
        rot = _VIEW_TO_CAMERA @ rot

        def to_camera(points: np.ndarray) -> np.ndarray:
            return (points - centroid) @ rot.T + [pan[0], pan[1], camera_distance]

        def project(points: np.ndarray) -> np.ndarray:
            """Camera coordinates -> (x, y) in pixels and depth."""
            z = np.maximum(points[:, 2], _MIN_DEPTH)
            return np.column_stack(
                [w / 2 + points[:, 0] * scale / z, h / 2 - points[:, 1] * scale / z, points[:, 2]]
            )

        # Atoms
        elements = [atom.element for atom in molecule.atoms]
        atoms = to_camera(np.array([atom.position for atom in molecule.atoms]))
        colors = np.array([element.cpk_color for element in elements]) / 255
        if highlighted_atoms:
            colors[list(highlighted_atoms)] = np.array(defaults._highlight_color()) / 255
        if vdw:
            radii = np.array([element.vdw_radius for element in elements]) * atom_scale
        elif licorice:
            radii = np.full(len(elements), bond_radius)
        else:
            radii = np.array([element.covalent_radius for element in elements]) * atom_scale
        points = project(atoms)
        visible = atoms[:, 2] > _MIN_DEPTH
        pixel_radii = radii * scale / np.where(visible, atoms[:, 2], 1.0)
        spheres = np.column_stack([points, pixel_radii, radii, colors])
        spheres = spheres[visible & (pixel_radii >= 0.5)]
        depths = [atoms[:, 2] - radii, atoms[:, 2] + radii]

        def sticks(a: np.ndarray, b: np.ndarray, half_widths, colors1, colors2) -> np.ndarray:
            long_enough = np.hypot(*(b - a)[:, :2].T) >= 1.0
            keep = (a[:, 2] > _MIN_DEPTH) & (b[:, 2] > _MIN_DEPTH) & long_enough
            return np.column_stack([a, b, half_widths, colors1, colors2])[keep]

        shapes = [(self._spheres, spheres)]
        if molecule.bonds and not vdw:
            i, j = np.array(molecule.bonds).T
            middle = np.maximum((atoms[i, 2] + atoms[j, 2]) / 2, _MIN_DEPTH)
            half_widths = np.maximum(1.0, bond_radius * scale / middle)
            bonds = sticks(points[i], points[j], half_widths, colors[i], colors[j])
            shapes.append((self._bonds, bonds))
        if show_cell and lattice is not None:
            corners = to_camera(np.array(np.meshgrid(*[[0, 1]] * 3)).reshape(3, -1).T @ lattice)
            # Edges join the corners that differ in one direction.
            edges = [(i, i | 1 << n) for i in range(8) for n in range(3) if not i >> n & 1]
            i, j = np.array(edges).T
            starts, ends = project(corners)[i], project(corners)[j]
            if cell_dash is not None and corners[:, 2].min() > _MIN_DEPTH:
                starts, ends = _dashes(starts, ends, *cell_dash)
            grey = np.full((len(starts), 3), 150 / 255)
            half_widths = np.full(len(starts), cell_line_width - 0.5)
            shapes.append((self._lines, sticks(starts, ends, half_widths, grey, grey)))
            depths.append(corners[:, 2])

        # Isosurfaces
        layers: list[np.ndarray] = []
        meshes = [mesh for mesh in isosurfaces or [] if len(mesh.faces)]
        if meshes:
            vertices = to_camera(np.concatenate([mesh.vertices for mesh in meshes]))
            corners_2d = project(vertices).astype(np.float32)
            surface = np.column_stack(
                [
                    corners_2d,
                    np.concatenate([mesh.normals for mesh in meshes]) @ rot.T,
                    np.repeat(
                        np.array([mesh.color for mesh in meshes]) / 255,
                        [len(mesh.vertices) for mesh in meshes],
                        axis=0,
                    ),
                ]
            )
            lobes = self._lobes(meshes)
            if vertices[:, 2].min() <= _MIN_DEPTH:
                lobes = [f[(vertices[f, 2] > _MIN_DEPTH).all(axis=1)] for f in lobes]
                lobes = [f for f in lobes if len(f)]
            outlines = [corners_2d[faces.ravel(), :2] for faces in lobes]
            boxes = [[*outline.min(axis=0), *outline.max(axis=0)] for outline in outlines]
            assigned = _assign_layers(np.array(boxes).reshape(-1, 4))
            layers = [
                np.concatenate([lobes[i] for i in np.flatnonzero(assigned == layer)])
                for layer in range(assigned.max(initial=-1) + 1)
            ]
            depths.append(vertices[:, 2])

        near = max(_MIN_DEPTH, min(d.min() for d in depths)) - 0.01
        far = max(d.max() for d in depths) + 0.01
        scene = np.zeros(24, dtype=np.float32)
        scene[0:3], scene[4:7] = defaults.light_dir, defaults.half_vec
        scene[8:11] = np.array(bg_color) / 255
        scene[12:16] = ambient, diffuse, specular, shininess
        scene[16:22] = w, h, near, max(far - near, 0.01), bond_radius, isosurface_alpha
        scene[22:24] = np.array([ssaa, len(layers)], dtype=np.uint32).view(np.float32)
        uniform = self._buffer(scene, "UNIFORM")

        def bind(pipeline: wgpu.GPURenderPipeline, *views: wgpu.GPUTextureView) -> dict:
            resources = [{"buffer": uniform, "offset": 0, "size": uniform.size}, *views]
            return self._device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0),
                entries=[{"binding": i, "resource": r} for i, r in enumerate(resources)],
            )

        def view(texture: wgpu.GPUTexture, layer: int) -> wgpu.GPUTextureView:
            return texture.create_view(dimension="2d", base_array_layer=layer, array_layer_count=1)

        encoder = self._device.create_command_encoder()

        def begin(
            color: wgpu.GPUTextureView,
            depth: wgpu.GPUTextureView | None,
            background: tuple[float, ...] = (0, 0, 0, 1),
        ) -> wgpu.GPURenderPassEncoder:
            keep = {"load_op": "clear", "store_op": "store"}
            return encoder.begin_render_pass(
                color_attachments=[{"view": color, "clear_value": background, **keep}],
                depth_stencil_attachment=depth
                and {
                    "view": depth,
                    "depth_clear_value": 1.0,
                    "depth_load_op": "clear",
                    "depth_store_op": "store",
                },
            )

        opaque_color = self._texture("color", (w, h, 1), "rgba8unorm")
        opaque_depth = self._texture("depth", (w, h, 1), "depth32float")
        background = tuple(float(c) for c in (*scene[8:11], 1.0))
        if transparent_bg:
            background = (0.0, 0.0, 0.0, 0.0)
        draw = begin(opaque_color.create_view(), opaque_depth.create_view(), background)
        for pipeline, instances in shapes:
            if len(instances):
                draw.set_pipeline(pipeline)
                draw.set_bind_group(0, bind(pipeline))
                draw.set_vertex_buffer(0, self._buffer(instances.astype(np.float32), "VERTEX"))
                draw.draw(4, len(instances))
        draw.end()

        size = (w, h, max(1, len(layers)))
        layer_color = self._texture("layer color", size, "rgba8unorm")
        layer_depth = self._texture("layer depth", size, "depth32float")
        if layers:
            surface_buffer = self._buffer(surface.astype(np.float32), "VERTEX")
            bound = bind(self._surfaces)
        for i, faces in enumerate(layers):
            draw = begin(view(layer_color, i), view(layer_depth, i))
            draw.set_pipeline(self._surfaces)
            draw.set_bind_group(0, bound)
            draw.set_vertex_buffer(0, surface_buffer)
            draw.set_index_buffer(self._buffer(faces.astype(np.uint32), "INDEX"), "uint32")
            draw.draw_indexed(faces.size)
            draw.end()

        output = self._texture("output", (width, height, 1), "rgba8unorm")
        draw = begin(output.create_view(), None)
        draw.set_pipeline(self._screen)
        views = [opaque_color.create_view(), opaque_depth.create_view()]
        views += [t.create_view(dimension="2d-array") for t in (layer_color, layer_depth)]
        draw.set_bind_group(0, bind(self._screen, *views))
        draw.draw(3)
        draw.end()
        self._device.queue.submit([encoder.finish()])
        data = self._device.queue.read_texture(
            {"texture": output}, {"bytes_per_row": 4 * width}, (width, height, 1)
        )
        return np.frombuffer(data, np.uint8).reshape(height, width, 4)
