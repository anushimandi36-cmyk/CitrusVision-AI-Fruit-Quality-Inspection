
"""Generate 3D synthetic citrus images using Blender.

Run from the project directory:

blender -b -t 2 --python scripts/blender_render.py -- --out blender_data --count 20

Creates simple 3D citrus mockups with automatic classification
labels and approximate 2D bounding-box annotations.

Research prototype only. Synthetic image quality and annotations
must be inspected before using the images for model training.
"""

import sys
import argparse
import random
import csv
import math

from pathlib import Path

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view


# --------------------------------------------------
# 1. CREATE MATERIALS
# --------------------------------------------------

def material(name, rgba, rough=0.65):
    """Create a material with a specified colour and roughness."""

    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgba, 1)

    m.use_nodes = True

    bs = m.node_tree.nodes.get("Principled BSDF")

    bs.inputs["Base Color"].default_value = (*rgba, 1)
    bs.inputs["Roughness"].default_value = rough

    return m


# --------------------------------------------------
# 2. ADD NATURAL FRUIT SURFACE VARIATION
# --------------------------------------------------

def add_surface_variation(fruit, rng):
    """Introduce subtle, reproducible irregularities in fruit geometry."""

    for vertex in fruit.data.vertices:

        x, y, z = vertex.co

        # Smooth surface variation using sine functions
        variation = (
            0.012 * math.sin(7 * x + 3 * y)
            + 0.009 * math.sin(11 * y + 4 * z)
            + 0.006 * math.sin(13 * z + 5 * x)
        )

        # Add small random irregularities
        variation += rng.uniform(-0.004, 0.004)

        # Move the vertex along its outward direction
        direction = vertex.co.normalized()

        vertex.co += direction * variation

    # Update the mesh after changing vertex positions
    fruit.data.update()


def add_surface_defects(fruit, defect_material, rng):
    """Create brown blemishes aligned with the fruit surface."""

    spots = []

    # Update object transforms for accurate world positions
    bpy.context.view_layer.update()

    # Use the fruit's actual surface vertices
    vertices = list(fruit.data.vertices)

    # Choose approximately 3–6 defects
    number_of_spots = rng.randint(3, 6)

    for _ in range(number_of_spots):

        # Prefer vertices on the upper/front surface
        candidates = [
            v for v in vertices
            if v.co.z > 0.1 and v.co.y < 0.3
        ]

        if not candidates:
            break

        vertex = rng.choice(candidates)

        # Convert local vertex coordinates to world coordinates
        world_position = fruit.matrix_world @ vertex.co

        # Transform surface normal into world space
        normal_matrix = fruit.matrix_world.inverted().transposed().to_3x3()

        world_normal = (
            normal_matrix @ vertex.normal
        ).normalized()

        # Offset slightly outside the fruit surface
        spot_position = world_position + world_normal * 0.01

        # Create flattened sphere as the blemish
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=24,
            ring_count=12,
            location=spot_position
        )

        spot = bpy.context.object
        spot.name = "surface_defect"

        # Orient the defect to follow the fruit normal
        spot.rotation_euler = world_normal.to_track_quat(
            "Z", "Y"
        ).to_euler()

        spot.scale = (
            rng.uniform(0.05, 0.09),
            rng.uniform(0.04, 0.07),
            0.006
        )

        spot.data.materials.append(defect_material)

        spots.append(spot)

    return spots


# --------------------------------------------------
# 3. SET UP THE BLENDER SCENE
# --------------------------------------------------

def setup():

    # Remove all existing objects
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    # Background environment
    world = bpy.context.scene.world
    world.color = (0.25, 0.25, 0.25)

    # Create camera
    bpy.ops.object.camera_add(
        location=(0, -5.2, 3.6)
    )

    cam = bpy.context.object

    direction = Vector((0, 0, 0.7)) - cam.location

    cam.rotation_euler = direction.to_track_quat(
        "-Z", "Y"
    ).to_euler()

    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 3.8

    bpy.context.scene.camera = cam

    # Create area light
    bpy.ops.object.light_add(
        type="AREA",
        location=(-3, -2, 5)
    )

    light = bpy.context.object

    light.data.energy = 500
    light.data.shape = "DISK"
    light.data.size = 4

    # Create conveyor-like surface
    bpy.ops.mesh.primitive_plane_add(
        size=200,
        location=(0, 0, -0.08)
    )

    conveyor = bpy.context.object

    conveyor.data.materials.append(
        material("conveyor", (0.13, 0.15, 0.16))
    )

    # Rendering configuration
    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 20

    scene.render.resolution_x = 256
    scene.render.resolution_y = 256
    scene.render.resolution_percentage = 100

    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    return scene


# --------------------------------------------------
# 4. GENERATE AUTOMATIC BOUNDING BOXES
# --------------------------------------------------

def bbox_for_object(scene, obj):
    """Project the object's 3D bounding box into image coordinates."""

    dg = bpy.context.evaluated_depsgraph_get()

    evaluated_object = obj.evaluated_get(dg)

    coords = [
        world_to_camera_view(
            scene,
            scene.camera,
            evaluated_object.matrix_world @ Vector(c)
        )
        for c in evaluated_object.bound_box
    ]

    W = scene.render.resolution_x
    H = scene.render.resolution_y

    minx = max(
        0,
        int(min(c.x for c in coords) * W)
    )

    maxx = min(
        W,
        int(max(c.x for c in coords) * W)
    )

    miny = max(
        0,
        int((1 - max(c.y for c in coords)) * H)
    )

    maxy = min(
        H,
        int((1 - min(c.y for c in coords)) * H)
    )

    return [minx, miny, maxx, maxy]


# --------------------------------------------------
# 5. MAIN DATASET GENERATION
# --------------------------------------------------

def main():

    argv = (
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv
        else []
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out",
        default="blender_data"
    )

    parser.add_argument(
        "--count",
        type=int,
        default=20
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=91
    )

    args = parser.parse_args(argv)

    # Reproducible random generation
    rng = random.Random(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Set up the scene
    scene = setup()

    # Fruit and defect materials
    orange = material(
        "orange_peel",
        (0.76, 0.27, 0.012)
    )

    darker = material(
        "brown_defect",
        (0.17, 0.065, 0.015)
    )

    records = []

    # Generate synthetic images
    for i in range(args.count):

        label = (
            "acceptable"
            if i % 2 == 0
            else "defective"
        )

        # Create the 3D fruit
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=48,
            ring_count=24,
            location=(
                rng.uniform(-0.3, 0.3),
                rng.uniform(-0.2, 0.2),
                0.76
            )
        )

        fruit = bpy.context.object
        fruit.name = "fruit"

        # Randomise fruit dimensions
        fruit.scale = (
            rng.uniform(0.62, 0.78),
            rng.uniform(0.62, 0.76),
            rng.uniform(0.66, 0.80)
        )

        # NEW: Apply natural surface irregularities
        add_surface_variation(fruit, rng)

        # Smooth shading
        bpy.ops.object.shade_smooth()

        # Apply fruit material
        fruit.data.materials.append(orange)

        spots = []

        # Generate defects for defective fruit
        if label == "defective":
            spots = add_surface_defects(
                fruit,
                darker,
                rng
            )    
    

            for _ in range(rng.randint(3, 6)):

                theta = rng.uniform(0.2, 1.3)
                phi = rng.uniform(0, math.tau)

                r = 0.69

                pos = (
                    fruit.location.x
                    + r * math.sin(theta) * math.cos(phi),

                    fruit.location.y
                    + r * math.sin(theta) * math.sin(phi),

                    fruit.location.z
                    + r * math.cos(theta)
                )

                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=16,
                    ring_count=8,
                    location=pos
                )

                spot = bpy.context.object

                spot.scale = (
                    0.095,
                    0.095,
                    0.045
                )

                spot.data.materials.append(darker)

                spots.append(spot)

        # Configure image appearance
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "Medium High Contrast"

        # Save rendered image
        filename = f"{i:04d}.png"

        scene.render.filepath = str(
            (out / filename).resolve()
        )

        bpy.ops.render.render(write_still=True)

        # Record image annotations
        bbox = bbox_for_object(scene, fruit)

        records.append([
            filename,
            label,
            *bbox
        ])

        # Remove defect objects
        for spot in spots:
            bpy.data.objects.remove(
                spot,
                do_unlink=True
            )

        # Remove fruit before generating the next one
        bpy.data.objects.remove(
            fruit,
            do_unlink=True
        )

    # Save annotation CSV
    with (out / "annotations.csv").open(
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "file",
            "label",
            "xmin",
            "ymin",
            "xmax",
            "ymax"
        ])

        writer.writerows(records)

    print(
        "Rendered",
        args.count,
        "3D images and annotation CSV to",
        out
    )


# --------------------------------------------------
# 6. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
