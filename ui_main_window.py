import os
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QProgressBar, QSlider, 
    QComboBox, QGroupBox, QFormLayout, QLineEdit,
    QFrame, QScrollArea, QMessageBox, QTextEdit, QFileDialog
)
from PyQt6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QTimer
from downloader import DownloaderThread
from generator import GeneratorThread

class CustomSlider(QWidget):
    def __init__(self, label_text, min_val, max_val, default_val, is_float=False):
        super().__init__()
        self.is_float = is_float
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 10)
        
        header_layout = QHBoxLayout()
        self.label = QLabel(label_text)
        self.val_label = QLabel(str(default_val))
        self.val_label.setStyleSheet("color: #bb86fc; font-weight: bold;")
        
        header_layout.addWidget(self.label)
        header_layout.addStretch()
        header_layout.addWidget(self.val_label)
        
        self.slider = QSlider(Qt.Orientation.Horizontal)
        if self.is_float:
            self.slider.setMinimum(int(min_val * 10))
            self.slider.setMaximum(int(max_val * 10))
            self.slider.setValue(int(default_val * 10))
        else:
            self.slider.setMinimum(min_val)
            self.slider.setMaximum(max_val)
            self.slider.setValue(default_val)
            
        self.slider.valueChanged.connect(self.update_val_label)
        
        layout.addLayout(header_layout)
        layout.addWidget(self.slider)
        self.setLayout(layout)
        
    def update_val_label(self, value):
        if self.is_float:
            self.val_label.setText(f"{value / 10.0:.1f}")
        else:
            self.val_label.setText(str(value))
            
    def get_value(self):
        if self.is_float:
            return self.slider.value() / 10.0
        return self.slider.value()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Video Studio (Local Generation Backend)")
        self.setMinimumSize(1100, 800)
        
        self.model_path = None
        self.downloader_thread = None
        self.generator_thread = None
        
        self.init_ui()
        
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # --- Left Panel (Settings) ---
        left_panel = QWidget()
        left_panel.setFixedWidth(360)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel("Video Studio")
        title.setObjectName("titleLabel")
        subtitle = QLabel("Standard Local Video Model")
        subtitle.setObjectName("subtitleLabel")
        
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        
        # Prompt Group
        prompt_group = QGroupBox("Text Prompt")
        prompt_layout = QVBoxLayout(prompt_group)
        
        prompt_label = QLabel("Positive Prompt:")
        prompt_label.setStyleSheet("color: #bb86fc; font-weight: bold; font-size: 12px;")
        prompt_layout.addWidget(prompt_label)
        
        self.prompt_input = QTextEdit()
        self.prompt_input.setPlaceholderText("e.g. A panda eating bamboo on a spaceship, high quality, 4k")
        self.prompt_input.setText("A highly detailed realistic panda eating bamboo on a glowing neon spaceship, cinematic lighting")
        self.prompt_input.setFixedHeight(70)
        prompt_layout.addWidget(self.prompt_input)
        
        neg_label = QLabel("Negative Prompt:")
        neg_label.setStyleSheet("color: #bb86fc; font-weight: bold; font-size: 12px; margin-top: 5px;")
        prompt_layout.addWidget(neg_label)
        
        self.neg_prompt_input = QTextEdit()
        self.neg_prompt_input.setPlaceholderText("e.g. blurry, low quality, distorted, extra limbs")
        self.neg_prompt_input.setText("blurry, low quality, distorted, ugly, static, flickers, text, watermark")
        self.neg_prompt_input.setFixedHeight(50)
        prompt_layout.addWidget(self.neg_prompt_input)
        
        scroll_layout.addWidget(prompt_group)
        
        # Settings Groups
        base_group = QGroupBox("Base Settings")
        base_layout = QFormLayout(base_group)
        
        self.res_combo = QComboBox()
        self.res_combo.addItems(["256x256 (Default)", "384x256 (Wide)", "256x384 (Tall)", "384x384", "512x512 (High Res)", "1280x720 (720p)", "1920x1080 (1080p)"])
        self.res_combo.setCurrentIndex(0)
        base_layout.addRow("Resolution:", self.res_combo)
        
        self.seed_input = QLineEdit("-1")
        self.seed_input.setPlaceholderText("Random (-1)")
        base_layout.addRow("Seed:", self.seed_input)
        
        # Save Directory Selection
        save_dir_layout = QHBoxLayout()
        self.save_dir_input = QLineEdit(os.getcwd())
        self.save_dir_input.setReadOnly(True)
        self.save_dir_btn = QPushButton("Browse...")
        self.save_dir_btn.clicked.connect(self.browse_save_directory)
        save_dir_layout.addWidget(self.save_dir_input)
        save_dir_layout.addWidget(self.save_dir_btn)
        base_layout.addRow("Save To:", save_dir_layout)
        
        scroll_layout.addWidget(base_group)
        
        gen_group = QGroupBox("Generation Parameters")
        gen_layout = QVBoxLayout(gen_group)
        self.frames_slider = CustomSlider("Number of Frames", 8, 32, 16)
        self.steps_slider = CustomSlider("Inference Steps", 10, 100, 40)
        self.guidance_slider = CustomSlider("Guidance Scale", 1.0, 15.0, 7.5, is_float=True)
        self.fps_slider = CustomSlider("Frames Per Second (FPS)", 4, 24, 8)
        
        gen_layout.addWidget(self.frames_slider)
        gen_layout.addWidget(self.steps_slider)
        gen_layout.addWidget(self.guidance_slider)
        gen_layout.addWidget(self.fps_slider)
        scroll_layout.addWidget(gen_group)
        
        scroll_layout.addStretch()
        scroll_area.setWidget(scroll_content)
        left_layout.addWidget(scroll_area)
        
        # Actions
        self.download_btn = QPushButton("Download Rendering Assets")
        self.download_btn.clicked.connect(self.start_download)
        left_layout.addWidget(self.download_btn)
        
        self.generate_btn = QPushButton("Render Video")
        self.generate_btn.clicked.connect(self.start_generation)
        self.generate_btn.setEnabled(False) # Needs model download first
        left_layout.addWidget(self.generate_btn)
        
        # --- Right Panel (Preview & Progress) ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Video Frame Preview
        self.video_frame = QFrame()
        self.video_frame.setObjectName("videoFrame")
        video_layout = QVBoxLayout(self.video_frame)
        self.preview_label = QLabel("No Video Generated\n\nClick Download to fetch the standard rendering files.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("color: #555555; font-size: 18px;")
        video_layout.addWidget(self.preview_label)
        
        right_layout.addWidget(self.video_frame, stretch=1)
        
        # Progress Area
        self.status_label = QLabel("Idle")
        self.status_label.setStyleSheet("color: #aaaaaa; margin-top: 10px;")
        right_layout.addWidget(self.status_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(20)
        right_layout.addWidget(self.progress_bar)
        
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)

    def browse_save_directory(self):
        selected_dir = QFileDialog.getExistingDirectory(self, "Select Save Location", self.save_dir_input.text())
        if selected_dir:
            self.save_dir_input.setText(selected_dir)

    def start_download(self):
        if self.downloader_thread and self.downloader_thread.isRunning():
            return
            
        self.download_btn.setEnabled(False)
        self.preview_label.setText("Downloading rendering parameters...\nThis is a standard assets download, it may take some time.")
        self.progress_bar.setValue(0)
        
        self.downloader_thread = DownloaderThread("damo-vilab/text-to-video-ms-1.7b")
        self.downloader_thread.progress_updated.connect(self.update_progress)
        self.downloader_thread.status_updated.connect(self.update_status)
        self.downloader_thread.download_complete.connect(self.on_download_complete)
        self.downloader_thread.download_error.connect(self.on_error)
        self.downloader_thread.start()
        
    def start_generation(self):
        if self.generator_thread and self.generator_thread.isRunning():
            return
            
        config = {
            'prompt': self.prompt_input.toPlainText(),
            'neg_prompt': self.neg_prompt_input.toPlainText(),
            'resolution': self.res_combo.currentText(),
            'frames': self.frames_slider.get_value(),
            'steps': self.steps_slider.get_value(),
            'guidance': self.guidance_slider.get_value(),
            'fps': self.fps_slider.get_value(),
            'seed': self.seed_input.text(),
            'save_dir': self.save_dir_input.text()
        }
        
        self.generate_btn.setEnabled(False)
        self.download_btn.setEnabled(False)
        self.preview_label.setText("Running local video rendering on GPU...\nPlease wait.")
        self.progress_bar.setValue(0)
        
        self.generator_thread = GeneratorThread(config)
        self.generator_thread.progress_updated.connect(self.update_progress)
        self.generator_thread.status_updated.connect(self.update_status)
        self.generator_thread.generation_complete.connect(self.on_generation_complete)
        self.generator_thread.generation_error.connect(self.on_error)
        self.generator_thread.start()

    def update_progress(self, val):
        self.anim = QPropertyAnimation(self.progress_bar, b"value")
        self.anim.setDuration(200)
        self.anim.setStartValue(self.progress_bar.value())
        self.anim.setEndValue(val)
        self.anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.anim.start()

    def update_status(self, msg):
        self.status_label.setText(msg)

    def on_download_complete(self, path):
        self.model_path = path
        self.download_btn.setText("Assets Ready")
        self.generate_btn.setEnabled(True)
        self.preview_label.setText("Assets loaded!\nEnter a prompt and click Render Video.")
        QMessageBox.information(self, "Download Complete", f"Video rendering files are ready.")

    def on_generation_complete(self, output_path):
        self.download_btn.setEnabled(True)
        self.generate_btn.setEnabled(True)
        self.preview_label.setText(f"Real Video Saved Successfully!\n\nLocation: {output_path}")
        self.preview_label.setStyleSheet("color: #03dac6; font-size: 20px; font-weight: bold;")
        
        QMessageBox.information(self, "Success", f"Video generation completed successfully!\nSaved to: {output_path}")
        
    def on_error(self, err_msg):
        self.download_btn.setEnabled(True)
        self.generate_btn.setEnabled(True)
        self.update_status("Error occurred.")
        self.progress_bar.setValue(0)
        QMessageBox.critical(self, "Error", f"An error occurred:\n{err_msg}")
