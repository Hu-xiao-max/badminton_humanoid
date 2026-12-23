# Source this before running anything that renders on a headless NVIDIA machine.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# A conda-provided value here can hide the system NVIDIA EGL driver.
if [ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  export __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d
fi
