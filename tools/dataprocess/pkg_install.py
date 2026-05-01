#!/usr/bin/env python3
"""
pkg_install.py - Auto-generate project files from alpha_description source.

This script processes the original alpha_description package (downloaded by the user)
and generates the files needed by the u0env project:
  - ros_ws/src/description_alpha/config/
  - ros_ws/src/description_alpha/meshes/
  - ros_ws/src/description_alpha/xacro/
  - ros_ws/src/stonefish_bluerov2/data/alpha5/ (STL -> OBJ, excluding robotiq/)

URDF files need to be generated manually using xacro after running this script.
See README.md for detailed instructions.

Usage:
    python tools/dataprocess/pkg_install.py [--project-root /path/to/u0env]

Dependencies:
    - trimesh (pip install trimesh)
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path constants (relative to project root)
# ---------------------------------------------------------------------------
ORIGIN_DIR = "ros_ws/src/description_alpha/origin/alpha_description"
TARGET_CONFIG_DIR = "ros_ws/src/description_alpha/config"
TARGET_MESHES_DIR = "ros_ws/src/description_alpha/meshes"
TARGET_XACRO_DIR = "ros_ws/src/description_alpha/xacro"
TARGET_URDF_DIR = "ros_ws/src/description_alpha/urdf"
TARGET_STONEFISH_DIR = "ros_ws/src/stonefish_bluerov2/data/alpha5"


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def log_step(msg: str) -> None:
    """Print a formatted step message."""
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def log_detail(msg: str) -> None:
    """Print a detail message."""
    print(f"  -> {msg}")


# ---------------------------------------------------------------------------
# Step 1: Copy and modify config files
# ---------------------------------------------------------------------------

def step_copy_config(project_root: Path, origin_dir: Path) -> None:
    """Copy config files from origin, applying project-specific modifications."""
    log_step("Step 1: Copy config files")

    src_config = origin_dir / "config"
    dst_config = project_root / TARGET_CONFIG_DIR

    if not src_config.exists():
        print(f"  ERROR: source config directory not found: {src_config}")
        sys.exit(1)

    # Clean target
    if dst_config.exists():
        shutil.rmtree(dst_config)
    shutil.copytree(src_config, dst_config)

    # Modify initial_positions.yaml: axis_d: 1.5746 -> axis_d: 0
    init_pos_file = dst_config / "initial_positions.yaml"
    if init_pos_file.exists():
        content = init_pos_file.read_text(encoding="utf-8")
        content = content.replace("axis_d: 1.5746", "axis_d: 0")
        init_pos_file.write_text(content, encoding="utf-8")
        log_detail(f"Modified {init_pos_file.relative_to(project_root)}: axis_d -> 0")
    else:
        log_detail(f"WARNING: {init_pos_file} not found, skipping modification")

    log_detail(f"Config files copied to {dst_config.relative_to(project_root)}/")


# ---------------------------------------------------------------------------
# Step 2: Copy mesh files
# ---------------------------------------------------------------------------

def step_copy_meshes(project_root: Path, origin_dir: Path) -> None:
    """Copy mesh STL files and LICENSE from origin."""
    log_step("Step 2: Copy mesh files")

    src_meshes = origin_dir / "meshes"
    dst_meshes = project_root / TARGET_MESHES_DIR

    if not src_meshes.exists():
        print(f"  ERROR: source meshes directory not found: {src_meshes}")
        sys.exit(1)

    if dst_meshes.exists():
        shutil.rmtree(dst_meshes)
    shutil.copytree(src_meshes, dst_meshes)

    log_detail(f"Mesh files copied to {dst_meshes.relative_to(project_root)}/")


# ---------------------------------------------------------------------------
# Step 3: Copy and modify xacro files
# ---------------------------------------------------------------------------

def _modify_xacro_content(content: str) -> str:
    """Apply all project-specific modifications to xacro file content."""

    # 1. Replace mesh path format:
    #    file://$(find ${description_package})/meshes/  ->  package://${description_package}/meshes/
    content = content.replace(
        "file://$(find ${description_package})/meshes/",
        "package://${description_package}/meshes/",
    )

    # 2. Replace hardcoded package name references:
    #    alpha_description  ->  description_alpha
    content = content.replace('"alpha_description"', '"description_alpha"')
    content = content.replace(
        "$(find alpha_description)/", "$(find description_alpha)/"
    )

    return content


def _modify_alpha_urdf_xacro(content: str) -> str:
    """Apply modifications specific to alpha.urdf.xacro."""

    # 1. axis_d joint: add rpy attribute and fix lower limit
    content = content.replace(
        '<origin xyz="-0.02 0 0.033" />',
        '<origin xyz="-0.02 0 0.033" rpy="0 1.5746 0"/>',
    )

    # 2. axis_d lower limit: -3.49 -> 0.0
    content = content.replace(
        'lower="-3.49" upper="3.49"',
        'lower="0.0" upper="3.49"',
    )

    # 3. Replace end effector section:
    #    Origin has standard_jaws directly included.
    #    Target has three options (standard_jaws commented, robotiq 2f-85 commented,
    #    robotiq hand-e active).
    old_ee_section = """\
    <xacro:include
      filename="$(find ${description_package})/xacro/end_effectors/standard_jaws.urdf.xacro" />

    <xacro:standard_jaws parent="${prefix}ee_base_link"
      prefix="${prefix}standard_jaws_"
      axis_a="${prefix}axis_a" description_package="${description_package}">
      <origin xyz="0 0 0" rpy="0 0 0" />
    </xacro:standard_jaws>

  </xacro:macro>"""

    new_ee_section = """\
    <!-- 挂载标准夹爪 -->
    <!-- <xacro:include filename="$(find ${description_package})/xacro/end_effectors/standard_jaws.urdf.xacro" />
    <xacro:standard_jaws parent="${prefix}ee_base_link"
      prefix="${prefix}standard_jaws_"
      axis_a="${prefix}axis_a" description_package="${description_package}">
      <origin xyz="0 0 0" rpy="0 0 0" />
    </xacro:standard_jaws> -->

    <!-- 挂载robotiq 2f-85夹爪 -->
    <!-- <xacro:include filename="$(find description_robotiq)/urdf/robotiq_85_gripper.urdf.xacro"/>
    <xacro:robotiq_85_gripper parent="${prefix}ee_base_link"
      prefix="${prefix}">
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </xacro:robotiq_85_gripper> -->

    <!-- 挂载robotiq hand-e夹爪 -->
    <xacro:include filename="$(find description_robotiq)/urdf/robotiq_hande_gripper.urdf.xacro"/>
    <xacro:robotiq_hande_gripper parent="${prefix}ee_base_link"
       prefix="${prefix}"
       axis_a="${prefix}axis_a" scale="0.5">
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </xacro:robotiq_hande_gripper>

  </xacro:macro>"""

    content = content.replace(old_ee_section, new_ee_section)

    return content


def step_copy_xacro(project_root: Path, origin_dir: Path) -> None:
    """Copy and modify xacro files from origin."""
    log_step("Step 3: Copy and modify xacro files")

    src_xacro = origin_dir / "xacro"
    dst_xacro = project_root / TARGET_XACRO_DIR

    if not src_xacro.exists():
        print(f"  ERROR: source xacro directory not found: {src_xacro}")
        sys.exit(1)

    # Clean target
    if dst_xacro.exists():
        shutil.rmtree(dst_xacro)
    shutil.copytree(src_xacro, dst_xacro)

    # Apply modifications to each xacro file
    xacro_files = list(dst_xacro.rglob("*.xacro"))
    for xacro_file in xacro_files:
        rel_path = xacro_file.relative_to(dst_xacro)
        content = xacro_file.read_text(encoding="utf-8")

        # Common modifications for all xacro files
        content = _modify_xacro_content(content)

        # Specific modifications for alpha.urdf.xacro
        if rel_path == Path("alpha.urdf.xacro"):
            content = _modify_alpha_urdf_xacro(content)
            log_detail("Applied alpha.urdf.xacro specific modifications")

        xacro_file.write_text(content, encoding="utf-8")
        log_detail(f"Modified {xacro_file.relative_to(project_root)}")

    log_detail(f"Xacro files copied and modified in {dst_xacro.relative_to(project_root)}/")


# ---------------------------------------------------------------------------
# Step 4: Convert STL to OBJ for Stonefish
# ---------------------------------------------------------------------------

def step_convert_obj(project_root: Path) -> None:
    """Convert STL mesh files to OBJ format for Stonefish simulation."""
    log_step("Step 4: Convert STL -> OBJ for Stonefish")

    try:
        import trimesh
    except ImportError:
        print("  ERROR: trimesh is not installed. Please install it with:")
        print("    pip install trimesh")
        sys.exit(1)

    src_meshes = project_root / TARGET_MESHES_DIR
    dst_alpha5 = project_root / TARGET_STONEFISH_DIR

    if not src_meshes.exists():
        print(f"  ERROR: meshes directory not found: {src_meshes}")
        sys.exit(1)

    # Collect all STL files
    stl_files = []
    for stl_file in src_meshes.rglob("*.stl"):
        rel_path = stl_file.relative_to(src_meshes)
        stl_files.append((stl_file, rel_path))

    if not stl_files:
        print("  WARNING: No STL files found in meshes directory")
        return

    # Simplification ratio: reduce to ~20% of original face count for faster simulation loading.
    SIMPLIFICATION_RATIO = 0.20

    # Convert each STL to OBJ with mesh simplification
    converted = 0
    for stl_file, rel_path in stl_files:
        obj_rel_path = rel_path.with_suffix(".obj")
        obj_file = dst_alpha5 / obj_rel_path

        log_detail(f"Converting {rel_path} -> {obj_rel_path}")

        try:
            mesh = trimesh.load(str(stl_file))
            original_faces = len(mesh.faces)

            # Simplify mesh to reduce face count
            target_faces = max(int(original_faces * SIMPLIFICATION_RATIO), 100)
            simplified = mesh.simplify_quadric_decimation(face_count=target_faces)
            simplified_faces = len(simplified.faces)

            # Ensure vertex normals are computed (required for proper
            # lighting in Stonefish; without normals the mesh appears black)
            simplified._vertex_normals = None  # clear cached normals
            _ = simplified.vertex_normals  # force re-computation

            ensure_dir(obj_file.parent)
            # Export with normals included
            simplified.export(str(obj_file), file_type="obj", include_normals=True)
            log_detail(
                f"  Faces: {original_faces} -> {simplified_faces} "
                f"({simplified_faces / original_faces:.0%})"
            )
            converted += 1
        except Exception as e:
            log_detail(f"  ERROR converting {rel_path}: {e}")

    log_detail(f"Converted {converted}/{len(stl_files)} STL files to OBJ")
    log_detail(f"OBJ files saved to {dst_alpha5.relative_to(project_root)}/")


# ---------------------------------------------------------------------------
# Print URDF generation instructions
# ---------------------------------------------------------------------------

def print_urdf_instructions(project_root: Path) -> None:
    """Print instructions for manually generating URDF file."""
    ws_src = project_root / "ros_ws" / "src"
    xacro_dir = project_root / TARGET_XACRO_DIR
    urdf_dir = project_root / TARGET_URDF_DIR

    log_step("Step 5: Generate URDF file (manual)")
    print(f"""
URDF file must be generated manually using the xacro tool.
Please run the following command in a terminal with ROS environment sourced:

  conda activate ros_env
  export ROS_PACKAGE_PATH={ws_src}:$ROS_PACKAGE_PATH
  mkdir -p {urdf_dir}
  xacro {xacro_dir}/alpha.config.xacro use_fake_hardware:=true use_sim:=false \\
    > {urdf_dir}/alpha_robotiq_hand-e.urdf

See README.md for more details.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Auto-generate project files from alpha_description source.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script requires:
  - trimesh (pip install trimesh)

URDF files need to be generated manually after running this script.
See README.md for detailed instructions.

The source directory should contain the downloaded alpha_description package:
  ros_ws/src/description_alpha/origin/alpha_description/

Example:
  python tools/dataprocess/pkg_install.py
  python tools/dataprocess/pkg_install.py --project-root /path/to/u0env
        """,
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Path to the u0env project root (default: auto-detect from script location)",
    )
    args = parser.parse_args()

    # Determine project root
    if args.project_root:
        project_root = Path(args.project_root).resolve()
    else:
        # Auto-detect: script is at tools/dataprocess/pkg_install.py
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent.parent

    print(f"Project root: {project_root}")

    # Validate source directory
    origin_dir = project_root / ORIGIN_DIR
    if not origin_dir.exists():
        print(f"\nERROR: Source directory not found: {origin_dir}")
        print("Please download the alpha_description package and place it at:")
        print(f"  {origin_dir}")
        print("\nSee README.md for instructions on obtaining the alpha_description package.")
        sys.exit(1)

    print(f"Source directory: {origin_dir}")

    # Execute steps
    step_copy_config(project_root, origin_dir)
    step_copy_meshes(project_root, origin_dir)
    step_copy_xacro(project_root, origin_dir)
    step_convert_obj(project_root)
    print_urdf_instructions(project_root)

    # Summary
    print(f"\n{'='*60}")
    print("  Generation Complete!")
    print(f"{'='*60}")
    print(f"""
Generated directories:
  - {TARGET_CONFIG_DIR}/
  - {TARGET_MESHES_DIR}/
  - {TARGET_XACRO_DIR}/
  - {TARGET_STONEFISH_DIR}/

Remaining steps:
  1. Generate URDF files manually (see instructions above)
  2. Build the ROS workspace: cd ros_ws && catkin_make
  3. Source the workspace: source ros_ws/devel/setup.bash
""")


if __name__ == "__main__":
    main()
