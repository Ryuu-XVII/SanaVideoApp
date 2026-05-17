# Video Studio (Local Video Synthesis Platform)

A highly responsive, beautiful native Windows desktop application for synthesized video rendering, built with Python, PyTorch, and PyQt6. This platform allows high-performance GPU-accelerated video synthesis from text descriptors entirely locally on your machine.

## Key Features

*   **Native Windows GUI**: Fully customized dark mode design with sleek animation systems, progress transitions, and micro-interactions.
*   **Local GPU Rendering Engine**: Utilizes PyTorch and CUDA to compile and execute rendering steps directly on your system's hardware.
*   **VRAM Optimizations**: Dynamic GPU memory management that allows complex video synthesis to run smoothly even on 8GB GPUs (such as the NVIDIA RTX 5070).
*   **Custom Parameter Sliders**: Tune parameters including rendering steps, motion scale (Guidance), frames count, and custom FPS outputs.
*   **Aspect Ratio Combinations**: Choose from pre-configured aspect ratios including standard, wide, tall, and high-definition sizes.
*   **Negative Prompt System**: Eliminate visual artifacts (like blur, watermark, text) dynamically during the compile process.
*   **Custom Save Directory**: Choose exactly where to write your final `.mp4` outputs.
*   **Automatic Naming Scheme**: Videos are saved with unique prompt-based filenames so you never lose track of your work.

## System Prerequisites

To run this platform locally on your GPU, you will need:
*   An NVIDIA GPU (e.g. RTX 30/40/50-series) with active CUDA drivers.
*   Python 3.10+ (specifically compatible with Python 3.14).

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/Ryuu-XVII/SanaVideoApp.git
   cd SanaVideoApp
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure you install the CUDA-supported version of PyTorch matching your CUDA Toolkit version).*

## Usage

Launch the platform:
```bash
python main.py
```

1. Click **"Download Rendering Assets"** to initialize and verify the local rendering engine data files.
2. Enter your rendering text prompt (and negative prompt to filter output anomalies).
3. Click **"Render Video"** and watch the steps process on your GPU in real time!
4. The synthesized `.mp4` file will be exported directly to your designated output folder.
