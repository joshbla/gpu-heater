import pyopencl as cl
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import time
import threading
import psutil

def init_gl(display):
    pygame.init()
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL)
    
    glViewport(0, 0, display[0], display[1])
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glTranslatef(0.0, 0.0, -5)

def compute_workload(ctx, queue):
    # Corrected OpenCL kernel code
    kernel_code = """
    __kernel void heavy_compute(__global float* output)
    {
        int gid = get_global_id(0);
        float result = 0.0f;
        float x = convert_float(gid);
        
        // Heavy computation loop
        for(int i = 0; i < 1000; i++) {
            x += convert_float(i);
            // Use native functions for better performance
            result += native_sin(x) * native_cos(x) * native_tan(x);
            result *= result;
            result += native_sqrt(result + 1.0f);
        }
        
        output[gid] = result;
    }
    """
    
    try:
        n = 1024 * 1024 * 64  # Large array size
        output_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=n * np.float32().itemsize)
        
        # Build program with options
        prg = cl.Program(ctx, kernel_code).build(options=['-cl-mad-enable', '-cl-fast-relaxed-math'])
        
        while True:
            prg.heavy_compute(queue, (n,), None, output_buf)
            queue.finish()
            
    except cl.RuntimeError as e:
        print(f"OpenCL Error: {e}")
        raise

def render_loop():
    rotation = 0
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return

        glClear(GL_COLOR_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -5)
        glRotatef(rotation, 3, 1, 1)

        # Draw complex geometry
        glBegin(GL_TRIANGLES)
        for _ in range(10000):
            glColor3f(np.random.random(), np.random.random(), np.random.random())
            glVertex3f(np.random.random(), np.random.random(), np.random.random())
            glVertex3f(np.random.random(), np.random.random(), np.random.random())
            glVertex3f(np.random.random(), np.random.random(), np.random.random())
        glEnd()

        pygame.display.flip()
        rotation = (rotation + 1) % 360

def monitor_usage():
    while True:
        cpu_percent = psutil.cpu_percent()
        memory_percent = psutil.virtual_memory().percent
        print(f"\rCPU: {cpu_percent}% | RAM: {memory_percent}%", end="")
        time.sleep(1)

def main():
    # Initialize display in main thread
    display = (800, 600)
    init_gl(display)
    
    # Initialize OpenCL
    try:
        platform = cl.get_platforms()[0]
        device = platform.get_devices()[0]
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx)
        
        print(f"Using OpenCL device: {device.name}")
        
        # Start monitoring thread
        monitor_thread = threading.Thread(target=monitor_usage)
        monitor_thread.daemon = True
        monitor_thread.start()
        
        # Start compute thread
        compute_thread = threading.Thread(target=compute_workload, args=(ctx, queue))
        compute_thread.daemon = True
        compute_thread.start()
        
        # Run render loop in main thread
        render_loop()
        
    except cl.RuntimeError as e:
        print(f"OpenCL initialization error: {e}")
    except KeyboardInterrupt:
        print("\nStopping GPU stress test...")
    finally:
        pygame.quit()

if __name__ == "__main__":
    print("Starting GPU stress test... Press Ctrl+C to stop")
    main()