import os
import sys
import time
from PyQt6.QtCore import QThread, pyqtSignal
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

# We will patch tqdm so it emits signals for our UI
class TqdmToQt(tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._callback = None

    def update(self, n=1):
        super().update(n)
        if hasattr(self, '_callback') and self._callback:
            if self.total is not None and self.total > 0:
                percent = int((self.n / self.total) * 100)
                self._callback(percent)

class DownloaderThread(QThread):
    progress_updated = pyqtSignal(int)
    status_updated = pyqtSignal(str)
    download_complete = pyqtSignal(str)
    download_error = pyqtSignal(str)

    def __init__(self, model_id="damo-vilab/text-to-video-ms-1.7b"):
        super().__init__()
        self.model_id = model_id

    def run(self):
        self.status_updated.emit(f"Starting real download for {self.model_id}...")
        self.progress_updated.emit(0)
        
        # Patch tqdm
        original_tqdm = tqdm
        def custom_tqdm(*args, **kwargs):
            t = TqdmToQt(*args, **kwargs)
            t._callback = self.progress_updated.emit
            return t
        
        import huggingface_hub.utils._http
        huggingface_hub.utils._http.tqdm = custom_tqdm
        import huggingface_hub.file_download
        huggingface_hub.file_download.tqdm = custom_tqdm

        model_path = os.path.join(os.getcwd(), "models", "text-to-video-ms-1.7b")
        try:
            self.status_updated.emit("Connecting to Assets Repository...")
            model_path = snapshot_download(
                repo_id=self.model_id,
                local_dir=model_path,
            )
            self.progress_updated.emit(100)
            self.status_updated.emit("Download complete!")
            self.download_complete.emit(model_path)
            
        except Exception as e:
            self.download_error.emit(str(e))
        finally:
            huggingface_hub.utils._http.tqdm = original_tqdm
            huggingface_hub.file_download.tqdm = original_tqdm
