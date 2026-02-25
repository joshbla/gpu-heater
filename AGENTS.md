# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This repo contains a single-file Python GPU stress test (`go.py`) that runs heavy OpenCL compute kernels and renders random OpenGL triangles via pygame. It has no formal dependency management (no `requirements.txt`), no tests, no linter config, and no build step.

### Python dependencies

`pyopencl`, `numpy`, `pygame`, `PyOpenGL`, `psutil` — installed globally via pip.

### System dependencies

- **pocl-opencl-icd**: CPU-based OpenCL runtime (no GPU available in the VM)
- **libglu1-mesa**: Required for `gluPerspective` in PyOpenGL
- **Xvfb**: Virtual framebuffer (pre-installed); display `:1` is already available

### Running the application

```
DISPLAY=:1 python3 /workspace/go.py
```

- The script runs an **infinite loop** (stress test). Kill it with `Ctrl+C` or `kill <PID>`.
- ALSA audio warnings are harmless (no sound card in VM).
- CPU usage will spike to ~100% by design.
- OpenCL runs on the CPU via pocl since there is no GPU in the cloud VM.

### No lint/test/build

There is no linter, test suite, or build step configured in this repo. The only verification is running `go.py` and confirming it starts, reports OpenCL device info, and renders the pygame window.
