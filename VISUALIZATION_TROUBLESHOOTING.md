# Pommerman Visualization Troubleshooting Guide

This guide outlines the steps and commands required to set up Pommerman's visualization on a Linux system (Ubuntu or Debian). The visualization system uses Pyglet with OpenGL for rendering, which can be problematic in various environments.

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Quick Diagnosis](#quick-diagnosis)
3. [Install System Dependencies](#install-system-dependencies)
4. [Verify OpenGL Installation](#verify-opengl-installation)
5. [Testing Commands](#testing-commands)
6. [Common Issues and Solutions](#common-issues-and-solutions)
   - [Issue 1: Graphics import error](#issue-1-graphics-import-error-you-will-not-be-able-to-render)
   - [Issue 2: Cannot render OpenGL not available](#issue-2-cannot-render-opengl-not-available)
   - [Issue 3: GLIBCXX Version Compatibility Error](#issue-3-glibcxx-version-compatibility-error)
   - [Issue 4: Window appears but is blank/black](#issue-4-window-appears-but-is-blankblack)
7. [Advanced Troubleshooting](#advanced-troubleshooting)
8. [Still Having Issues?](#still-having-issues)

## System Requirements

### Hardware Requirements
- **GPU**: Any modern GPU with OpenGL support (integrated or dedicated)
- **RAM**: Minimum 4GB (8GB recommended)
- **Display**: X11 display server (for Linux)

### Software Requirements
- **Python**: 3.10+ (3.12 recommended)
- **OpenGL**: Version 2.1+ support
- **X11**: For Linux systems
- **Graphics drivers**: Up-to-date drivers for your GPU

### Graphics Driver Check
Before proceeding, verify your graphics drivers are properly installed:

```bash
# Check NVIDIA GPU (if applicable)
nvidia-smi

# Check general graphics hardware
lspci | grep -i vga

# Check OpenGL version
glxinfo | grep "OpenGL version"
```

If you don't have proper graphics drivers installed, install them first:
```bash
# For NVIDIA GPUs
sudo apt install -y nvidia-driver-535  # or latest version
sudo reboot

# For AMD GPUs
sudo apt install -y mesa-vulkan-drivers
```

## Quick Diagnosis

### Test if visualization works:

After installing the virtual environment `pommerman_student` as described in the instruction sheet, run the following to test the visualization: 

```bash
# Navigate to the project directory
cd /home/tobi/deployment/pommerman_challenge/pommermanstudents/pommerman_students

conda activate pommerman_student

# Test basic visualization
python examples/simple_ffa_run.py
```

**If this works and you see the game running, you're good! You don't need this guide.** 🎉

### Check for common error messages:
- `Graphics import error! You will not be able to render`
- `Cannot render: OpenGL not available`
- `Could not create GL context`
- `No display available`

## Install System Dependencies

### Ubuntu/Debian:
```bash
# Update package list
sudo apt update

# Install essential graphics libraries
sudo apt install -y \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libglib2.0-0 \
    libxrender1 \
    libxext6 \
    libx11-6 \
    libxrandr2 \
    libxss1 \
    libgconf-2-4 \
    libxcomposite1 \
    libxcursor1 \
    libxdamage1 \
    libxfixes3 \
    libxi6 \
    libxtst6 \
    libnss3 \
    libxss1 \
    libgconf-2-4 \
    libxrandr2 \
    libasound2 \
    libpangocairo-1.0-0 \
    libatk1.0-0 \
    libcairo-gobject2 \
    libgtk-3-0 \
    libgdk-pixbuf2.0-0

# Install X11 development libraries
sudo apt install -y \
    libx11-dev \
    libxext-dev \
    libxrender-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev

# Install OpenGL utilities
sudo apt install -y mesa-utils
```

In some cases, the visualization works after installing these packages and rebooting the PC! 

## Verify OpenGL Installation

```bash
# Activate the conda environment
conda activate pommerman_student

# Check OpenGL version
glxinfo | grep "OpenGL version"

# Check if OpenGL is working
glxgears

# Test with Python
python -c "import pyglet; print('Pyglet version:', pyglet.version); from pyglet.gl import *; print('OpenGL available')"
```

## Testing Commands

### 1. Basic Visualization Test
```bash
conda activate pommerman_student

# Test the simple example
cd /home/tobi/deployment/pommerman_challenge/pommermanstudents/pommerman_students
python examples/simple_ffa_run.py
```

### 2. Test with Different Render Modes
```bash
# Test with human rendering
python -c "
import pommerman
from pommerman import agents
agent_list = [agents.SimpleAgent(), agents.SimpleAgent()]
env = pommerman.make('PommeFFACompetition-v0', agent_list, render_mode='human')
env.reset()
env.render()
print('Visualization test successful!')
env.close()
"
```

### 3. Test OpenGL Context Creation
```bash
python -c "
import pyglet
from pyglet.gl import *
try:
    window = pyglet.window.Window(800, 600)
    print('OpenGL context created successfully!')
    window.close()
except Exception as e:
    print('OpenGL context creation failed:', e)
"
```

### 4. Test Display Environment
```bash
# Check DISPLAY variable
echo $DISPLAY

# Test X11 connection
xwininfo -root

# Test if X11 forwarding works (for SSH)
xeyes
```

## Common Issues and Solutions

### Issue 1: "Graphics import error! You will not be able to render"

**Symptoms:**
- Error message during import
- No visualization window appears

**Solutions:**

1. **Install missing OpenGL libraries:**
```bash
# Ubuntu/Debian
sudo apt install -y libgl1-mesa-glx libgl1-mesa-dri
```

2. **Reinstall Pyglet:**
```bash
pip uninstall pyglet
pip install pyglet[optional]
```

### Issue 2: "Cannot render: OpenGL not available"

**Symptoms:**
- Pyglet imports successfully
- OpenGL context creation fails
- Window creation fails

**Solutions:**

1. **Check OpenGL support:**
```bash
glxinfo | grep "OpenGL version"
# Should show OpenGL 2.1 or higher
```

2. **Install missing OpenGL development libraries:**
```bash
sudo apt install -y libgl1-mesa-dev libglu1-mesa-dev
```

3. **Set OpenGL environment variables:**
```bash
export MESA_GL_VERSION_OVERRIDE=3.3
export MESA_GLSL_VERSION_OVERRIDE=330
```

### Issue 3: GLIBCXX Version Compatibility Error

**Symptoms:**
- Error messages like:
```
libGL error: MESA-LOADER: failed to open iris: /usr/lib/dri/iris_dri.so: cannot open shared object file: No such file or directory (search paths /usr/lib/x86_64-linux-gnu/dri:\${ORIGIN}/dri:/usr/lib/dri, suffix _dri)
libGL error: failed to load driver: iris
libGL error: MESA-LOADER: failed to open swrast: /home/user/miniconda3/envs/pommerman_student/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by /lib/x86_64-linux-gnu/libLLVM-15.so.1) (search paths /usr/lib/x86_64-linux-gnu/dri:\${ORIGIN}/dri:/usr/lib/dri, suffix _dri)
libGL error: failed to load driver: swrast
Graphics import error! You will not be able to render --> Could not create GL context
```

**Solution:**

This error occurs when there's a version mismatch between the system's libstdc++ library and the one provided by your conda environment. The conda environment's libstdc++ is older and missing required symbols that the system's graphics drivers need.

**Fix:**
```bash
# Export the system's libstdc++ library to override the conda version
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

# Then run your visualization
conda activate pommerman_student
python examples/simple_ffa_run.py
```

**What this does:**
- `LD_PRELOAD` tells the dynamic linker to load the specified library before any other libraries
- `/usr/lib/x86_64-linux-gnu/libstdc++.so.6` is the system's standard C++ library with newer GLIBCXX symbols
- This overrides the conda environment's older libstdc++ library that's causing the version conflict

**Permanent solution:**
Add the export command to your shell profile:
```bash
echo 'export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6' >> ~/.bashrc
source ~/.bashrc
```

### Issue 4: Window appears but is blank/black

**Symptoms:**
- Window opens successfully
- No game content visible
- Black or blank window

**Solutions:**

1. **Check if rendering is actually happening:**
```bash
# Add debug output to see if render() is called
python -c "
import pommerman
from pommerman import agents
agent_list = [agents.SimpleAgent(), agents.SimpleAgent()]
env = pommerman.make('PommeFFACompetition-v0', agent_list, render_mode='human')
env.reset()
print('Environment reset successful')
env.render()
print('Render called successfully')
time.sleep(2)  # Wait to see if window appears
env.close()
"
```

2. **Check window focus and visibility:**
```bash
# Make sure window is in focus
# Try clicking on the window
# Check if window is minimized
```

3. **Update graphics drivers:**

Make sure you have an up-to-date version of graphics drivers (see above).

## Advanced Troubleshooting

### Debug OpenGL Context Creation

```bash
# Enable OpenGL debugging
export MESA_DEBUG=1
export LIBGL_DEBUG=verbose

# Run with debug output
python examples/simple_ffa_run.py
```

### Check Graphics Card Information

```bash
# List graphics cards
lspci | grep -i vga

# Check OpenGL capabilities
glxinfo | grep -E "(OpenGL|GLX)"

# Check if hardware acceleration is working
glxinfo | grep "direct rendering"
# Should show "Yes"
```

### Test with Minimal Example

```bash
# Create minimal test script
cat > test_graphics.py << 'EOF'
import pyglet
from pyglet.gl import *

def test_graphics():
    try:
        # Create window
        window = pyglet.window.Window(800, 600, "Test")
        
        @window.event
        def on_draw():
            window.clear()
            # Draw a simple rectangle
            glColor3f(1.0, 0.0, 0.0)  # Red
            glBegin(GL_QUADS)
            glVertex2f(100, 100)
            glVertex2f(200, 100)
            glVertex2f(200, 200)
            glVertex2f(100, 200)
            glEnd()
        
        print("Graphics test successful! Window should appear.")
        pyglet.app.run()
        
    except Exception as e:
        print(f"Graphics test failed: {e}")

if __name__ == "__main__":
    test_graphics()

----------

python test_graphics.py
```

## Still Having Issues?

If you continue to have problems after following this guide, you should ask a chatbot of your choice for additional assistance. Provide them with:
- Your specific error messages
- Your system information (OS, GPU, Python version)
- What steps you've already tried from this guide

This will help them provide more targeted troubleshooting advice for your specific situation.