import os
import torch
import time
import re
from PyQt6.QtCore import QThread, pyqtSignal
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video

class GeneratorThread(QThread):
    progress_updated = pyqtSignal(int)
    status_updated = pyqtSignal(str)
    generation_complete = pyqtSignal(str)
    generation_error = pyqtSignal(str)

    def __init__(self, config):
        super().__init__()
        self.config = config

    def run(self):
        try:
            model_id = self.config.get('model_id', "damo-vilab/text-to-video-ms-1.7b")
            prompt = self.config.get('prompt', "A panda eating bamboo on a spaceship")
            neg_prompt = self.config.get('neg_prompt', "")
            steps = self.config.get('steps', 40)
            guidance = self.config.get('guidance', 7.5)
            frames = self.config.get('frames', 16)
            fps = self.config.get('fps', 8)
            seed = int(self.config.get('seed', -1))
            
            # Parse resolution (e.g. "384x256 (Wide)")
            resolution_str = self.config.get('resolution', "256x256")
            clean_res = resolution_str.split(" ")[0]
            width, height = map(int, clean_res.split("x"))
            
            # Use local path if downloaded, else it will fetch
            local_model_path = os.path.join(os.getcwd(), "models", "text-to-video-ms-1.7b")
            if os.path.exists(local_model_path):
                model_id = local_model_path
                
            self.status_updated.emit("Checking GPU (CUDA) availability...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                self.status_updated.emit("CUDA not available. Running on CPU (this will be slow!)...")
            else:
                self.status_updated.emit("CUDA available. Loading model into GPU...")

            self.status_updated.emit("Loading Diffusers Video Pipeline...")
            self.progress_updated.emit(5)
            
            # Use CPU float32 if CUDA is not available, as float16 is not supported on CPU
            torch_dtype = torch.float16 if device == "cuda" else torch.float32
            variant = "fp16" if device == "cuda" else None

            pipeline = DiffusionPipeline.from_pretrained(
                model_id, 
                torch_dtype=torch_dtype, 
                variant=variant
            )
            
            # Crucial for 8GB VRAM, try to offload to CPU if accelerate is installed and device is CUDA
            if device == "cuda":
                try:
                    pipeline.enable_model_cpu_offload()
                    self.status_updated.emit("Pipeline loaded with CPU offloading (saves VRAM).")
                except Exception as e:
                    self.status_updated.emit("Accelerate not found. Loading pipeline directly to GPU...")
                    pipeline = pipeline.to("cuda")
            else:
                pipeline = pipeline.to("cpu")
            
            self.status_updated.emit("Processing Prompt and preparing generation...")
            self.progress_updated.emit(10)
            
            generator = torch.Generator().manual_seed(seed) if seed != -1 else None

            # Callback for diffusers to update UI progress bar
            def progress_callback(step_index, timestep, latents):
                if self.isInterruptionRequested():
                    raise InterruptedError("Generation cancelled.")
                progress = 10 + int((step_index / steps) * 80)
                self.progress_updated.emit(progress)
                self.status_updated.emit(f"Denoising Step {step_index+1}/{steps}...")

            try:
                video_frames = pipeline(
                    prompt=prompt,
                    negative_prompt=neg_prompt if neg_prompt else None,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    num_frames=frames,
                    height=height,
                    width=width,
                    generator=generator,
                    callback=progress_callback,
                    callback_steps=1
                ).frames[0]
            except InterruptedError:
                self.status_updated.emit("Generation cancelled.")
                return
            
            if self.isInterruptionRequested():
                self.status_updated.emit("Generation cancelled.")
                return

            self.status_updated.emit("Decoding and Saving Video...")
            self.progress_updated.emit(95)
            
            # Generate prompt-based clean filename
            clean_prompt = re.sub(r'[^a-zA-Z0-9\s-]', '', prompt).strip().replace(' ', '_').lower()
            clean_prompt = clean_prompt[:30] if len(clean_prompt) > 30 else clean_prompt
            if not clean_prompt:
                clean_prompt = "generated_video"
                
            timestamp = int(time.time())
            actual_seed = seed if seed != -1 else timestamp
            filename = f"{clean_prompt}_seed_{actual_seed}_{timestamp}.mp4"
            
            # Save Location
            save_directory = self.config.get('save_dir', os.getcwd())
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
                
            output_path = os.path.join(save_directory, filename)
            export_to_video(video_frames, output_path, fps=fps)
            
            self.progress_updated.emit(100)
            self.status_updated.emit("Generation complete!")
            self.generation_complete.emit(output_path)
            
        except Exception as e:
            self.generation_error.emit(str(e))
