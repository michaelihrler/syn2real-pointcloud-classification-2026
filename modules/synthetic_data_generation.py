import os
import json
import numpy as np
import open3d as o3d
from modules.config import DATA_DIR
import argparse

# -------------------------------------------------
# Command-line arguments
# -------------------------------------------------
parser = argparse.ArgumentParser(
    description="Synthetic point cloud generation from STL files."
)
parser.add_argument("--min_depth", type=float, default=700.0,
                    help="Minimum camera distance in millimeters")
parser.add_argument("--max_depth", type=float, default=1200.0,
                    help="Maximum camera distance in millimeters")
parser.add_argument("--num_distances", type=int, default=4,
                    help="Number of discrete depth levels")
parser.add_argument("--num_positions_per_distance", type=int, default=50    ,
                    help="Number of camera positions per depth level")
args = parser.parse_args()

MIN_DEPTH = args.min_depth
MAX_DEPTH = args.max_depth
NUM_DISTANCES = args.num_distances
NUM_POSITIONS_PER_DISTANCE = args.num_positions_per_distance

STL_DIR = os.path.join(DATA_DIR, "stl_files")
SYNTH_DIR = os.path.join(DATA_DIR, "synthetic")

CLASSES = {
    "barrier",
    "boat",
    "car",
    "cone",
    "dog",
    "frog",
    "jet",
    "locomotive",
    "shark",
    "truck"
}

# Kinect v2 depth intrinsics
CAM_WIDTH = 512
CAM_HEIGHT = 424
fx = 365.0
fy = 365.0
cx = 256.0
cy = 212.0


def generate_spherical_positions(min_dist, max_dist, num_distances, num_positions_per_distance):
    """
    Generate (distance, theta, phi) camera positions using the Golden Spiral
    method to achieve a uniform distribution on a sphere.
    """
    # Compute discrete depth values
    if num_distances > 1:
        distances = np.linspace(min_dist, max_dist, num_distances)
    else:
        distances = [(min_dist + max_dist) / 2.0]

    positions = []

    # Golden ratio constant
    GOLDEN_RATIO = (1 + np.sqrt(5)) / 2.0
    N = num_positions_per_distance

    for i in range(N):
        # Polar angle (theta): uniform distribution of cos(theta)
        theta = np.arccos(1 - 2 * (i + 0.5) / N)

        # Azimuth angle (phi): golden ratio rotation
        phi = (2 * np.pi * i / GOLDEN_RATIO) % (2 * np.pi)

        # Combine angles with each distance
        for dist in distances:
            positions.append((dist, theta, phi))

    print(f"Generated {len(positions)} unique spherical camera positions.")
    return positions


def spherical_to_cartesian(distance, theta, phi, center, mesh_extents):
    """
    Convert spherical coordinates to Cartesian camera position.
    The camera always looks at the object center.
    """
    direction = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])

    cam_pos = center + distance * direction
    cam_lookat = center

    return cam_pos, cam_lookat


def remove_outliers(points, z_thresh=3.0):
    """Remove statistical outliers from point cloud data."""
    if len(points) < 5:
        return points
    mean = np.mean(points, axis=0)
    dists = np.linalg.norm(points - mean, axis=1)
    mask = dists < (np.mean(dists) + z_thresh * np.std(dists))
    return points[mask]


def add_kinect_noise(points, depth_scale=0.002, xy_factor=0.3, z_factor=1.0):
    """Simulate Kinect v2 depth noise."""
    if len(points) == 0:
        return points

    depths = points[:, 2]
    sigma = depths * depth_scale

    noise = np.zeros_like(points)
    noise[:, 0] = np.random.normal(0, sigma * xy_factor)
    noise[:, 1] = np.random.normal(0, sigma * xy_factor)
    noise[:, 2] = np.random.normal(0, sigma * z_factor)

    return points + noise


def simulate_kinect_pcd(mesh, cam_pos, cam_lookat):
    """Simulate Kinect depth capture using ray casting."""
    scene = o3d.t.geometry.RaycastingScene()
    _ = scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    xx, yy = np.meshgrid(np.arange(CAM_WIDTH), np.arange(CAM_HEIGHT))
    x_cam = (xx - cx) / fx
    y_cam = (yy - cy) / fy

    dirs_cam = np.stack([x_cam, -y_cam, np.ones_like(x_cam)], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    cam_pos = np.array(cam_pos, dtype=np.float32)
    forward = np.array(cam_lookat) - cam_pos
    forward /= np.linalg.norm(forward)

    up = np.array([0, 0, 1], dtype=np.float32)
    right = np.cross(forward, up)
    up = np.cross(right, forward)

    R = np.stack([right, up, forward], axis=1)
    dirs_world = dirs_cam @ R.T

    rays = np.concatenate(
        [np.tile(cam_pos, (CAM_HEIGHT, CAM_WIDTH, 1)), dirs_world],
        axis=-1
    ).reshape(-1, 6).astype(np.float32)

    ans = scene.cast_rays(o3d.core.Tensor(rays))
    hit = ans["t_hit"].numpy()
    mask = np.isfinite(hit)

    dirs_cam_flat = dirs_cam.reshape(-1, 3)
    valid_hit = hit[mask]
    valid_dirs = dirs_cam_flat[mask]

    pts_cam = valid_hit[:, None] * valid_dirs

    if len(pts_cam) == 0:
        return o3d.geometry.PointCloud(), 0

    pts_cam = add_kinect_noise(pts_cam)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_cam)
    return pcd, len(pts_cam)


def downsample_pcd(pcd, max_points=700):
    """Downsample the point cloud to a maximum number of points."""
    if len(pcd.points) > max_points:
        points = np.asarray(pcd.points)
        indices = np.random.choice(len(points), max_points, replace=False)
        downsampled_pcd = o3d.geometry.PointCloud()
        downsampled_pcd.points = o3d.utility.Vector3dVector(points[indices])
        return downsampled_pcd
    return pcd


# -------------------------------------------------
# Main synthetic data generation loop
# -------------------------------------------------
meta = {}
os.makedirs(SYNTH_DIR, exist_ok=True)

all_spherical_positions = generate_spherical_positions(
    MIN_DEPTH,
    MAX_DEPTH,
    NUM_DISTANCES,
    NUM_POSITIONS_PER_DISTANCE,
)

NUM_SAMPLES_PER_CLASS = len(all_spherical_positions)

for cls_name in CLASSES:
    stl_path = os.path.join(STL_DIR, f"{cls_name}.stl")
    output_dir = os.path.join(SYNTH_DIR, cls_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nGenerating {NUM_SAMPLES_PER_CLASS} samples for class '{cls_name}'")
    mesh = o3d.io.read_triangle_mesh(stl_path)

    if not mesh.has_triangles():
        print(f"Mesh is empty: {cls_name}")
        continue

    bbox = mesh.get_axis_aligned_bounding_box()
    extents = bbox.get_extent()
    object_center = bbox.get_center()

    print(
        f"Scaled size of {cls_name}: "
        f"{extents[0]:.2f} x {extents[1]:.2f} x {extents[2]:.2f}"
    )

    mesh.compute_vertex_normals()

    for i, (distance, theta, phi) in enumerate(all_spherical_positions):
        cam_pos, cam_lookat = spherical_to_cartesian(
            distance, theta, phi, object_center, extents
        )

        pcd, n_points_orig = simulate_kinect_pcd(
            mesh, cam_pos, cam_lookat
        )

        pcd = downsample_pcd(pcd, max_points=700)
        n_points_final = len(pcd.points)

        fname = f"{cls_name}_{i:03d}.ply"
        fpath = os.path.join(output_dir, fname)

        if n_points_final > 0:
            o3d.io.write_point_cloud(fpath, pcd)
            meta[fname] = {
                "class": cls_name,
                "n_points_original": int(n_points_orig),
                "n_points_final": int(n_points_final),
                "cam_distance_mm": float(distance),
                "spherical_coords": [float(distance), float(theta), float(phi)],
                "camera_position_mm": cam_pos.tolist(),
                "object_center_mm": object_center.tolist(),
                "object_extents_mm": extents.tolist(),
                "camera_resolution": [CAM_WIDTH, CAM_HEIGHT],
            }
        else:
            print(
                f"Empty point cloud for {fname} "
                f"(Dist={distance:.0f}, Theta={theta:.2f}, Phi={phi:.2f})"
            )

    print(f"Finished class '{cls_name}'")

json_path = os.path.join(SYNTH_DIR, "metadata.json")
with open(json_path, "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nMetadata saved to {json_path}")
