"""
YOLO Human-in-the-Loop Active Learning — Pure Manual Video Annotator
"""

import tkinter as tk
from tkinter import messagebox, filedialog
from pathlib import Path
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from dataset_manager import DatasetManager


# ---------------------------------------------------------------------------
# Frame cache — LRU-style bounded dict
# ---------------------------------------------------------------------------
class FrameCache(OrderedDict):
    """Bounded OrderedDict that evicts oldest entries when full."""

    def __init__(self, maxsize=300):
        super().__init__()
        self.maxsize = maxsize

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        if len(self) > self.maxsize:
            self.popitem(last=False)


# ---------------------------------------------------------------------------
# Custom Sliding Toggle Switch Widget
# ---------------------------------------------------------------------------
class ToggleSwitch(tk.Canvas):
    """Custom Tkinter Toggle Switch styled for dark mode."""
    def __init__(self, parent, width=50, height=24, bg="#1e1e2e", active_color="#f38ba8", inactive_color="#313244", handle_color="#cdd6f4", command=None, **kwargs):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, **kwargs)
        self.width = width
        self.height = height
        self.active_color = active_color
        self.inactive_color = inactive_color
        self.handle_color = handle_color
        self.command = command
        
        self.is_on = False
        
        self.bind("<Button-1>", self.toggle)
        self.draw()

    def draw(self):
        self.delete("all")
        r = self.height / 2
        # Draw background capsule
        self.create_oval(0, 0, self.height, self.height, fill=self.active_color if self.is_on else self.inactive_color, outline="")
        self.create_oval(self.width - self.height, 0, self.width, self.height, fill=self.active_color if self.is_on else self.inactive_color, outline="")
        self.create_rectangle(r, 0, self.width - r, self.height, fill=self.active_color if self.is_on else self.inactive_color, outline="")
        
        # Draw slide circle handle
        padding = 2
        if self.is_on:
            self.create_oval(self.width - self.height + padding, padding, self.width - padding, self.height - padding, fill=self.handle_color, outline="")
        else:
            self.create_oval(padding, padding, self.height - padding, self.height - padding, fill=self.handle_color, outline="")

    def toggle(self, event=None):
        self.is_on = not self.is_on
        self.draw()
        if self.command:
            self.command(self.is_on)

    def get(self):
        return self.is_on

    def set(self, val):
        self.is_on = bool(val)
        self.draw()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class AnnotatorApp:
    """Tkinter GUI for pure frame-by-frame video annotation (YOLO format export)."""

    # Playback states
    STATE_FROZEN = "frozen"
    STATE_PLAYING = "playing"
    STATE_PAUSED = "paused"
    STATE_ENDED = "ended"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Video Frame Annotator (CVAT-Style)")
        self.root.configure(bg="#1e1e2e")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # ---- Dataset & Video state (defined by user before annotation) -------
        self.dataset = None
        self.video_path = ""
        self.cap = None
        self.video_fps = 30.0
        self.total_frames = 0
        self.video_w = 640
        self.video_h = 480

        # ---- Frame buffer & annotations --------------------------------------
        self.frame_cache = FrameCache(maxsize=300)
        self.annotations = {}          # frame_idx -> {box: [x1, y1, x2, y2], class_id: 0}
        self.current_frame_idx = 0
        self.current_display_frame = None  # numpy BGR frame being displayed
        self.cap_next_idx = 0          # Tracks internal opencv capture position

        # ---- Classes definition -----------------------------------------------
        self.classes = {0: "Job"}

        # ---- Box state --------------------------------------------------------
        self.active_box = None         # [x1, y1, x2, y2] or None
        self.default_box_size = None   # (w, h) or None — sticky size from Set Size
        self.active_class_id = 0
        self.active_class_name = self.classes.get(0, "Job")

        # ---- Mouse interaction state ------------------------------------------
        self.mouse_mode = None         # "drag" or "draw" or "pan" or None
        self.drag_offset = (0, 0)
        self.draw_start = (0, 0)

        # ---- Zoom & Pan state -------------------------------------------------
        self.zoom_factor = 1.0         # 1.0 = Fit to canvas
        self.pan_x = 320.0             # Center of view in frame coords
        self.pan_y = 240.0
        self._total_scale = 1.0
        self._c_left = 0.0
        self._c_top = 0.0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0
        self.interaction_mode = "draw" # "draw" or "pan"
        self._pan_start = (0, 0)
        self._rclick_start = (0, 0)
        self._rclick_moved = False
        self._resize_job = None

        # ---- Playback ---------------------------------------------------------
        self.state = self.STATE_FROZEN
        self.speed_factor = 1.0
        self.after_id = None

        # ---- Build UI ---------------------------------------------------------
        self._build_ui()

        # ---- Background saving thread ------------------------------------------
        import queue
        import threading
        self.save_queue = queue.Queue()
        self.save_thread = threading.Thread(target=self._save_worker, daemon=True)
        self.save_thread.start()

        # Auto-load from config if both paths are specified and exist
        loaded_from_config = False
        if getattr(config, 'DATASET_DIR', None) and getattr(config, 'SOURCE', None):
            try:
                ds_p = Path(config.DATASET_DIR)
                src_p = Path(config.SOURCE)
                if src_p.is_file():
                    self._load_project(str(src_p), str(ds_p))
                    loaded_from_config = True
            except Exception:
                loaded_from_config = False

        if not loaded_from_config:
            self.root.after(150, self._initial_display)

    # ===================================================================
    # UI construction
    # ===================================================================
    def _build_ui(self):
        bg = "#1e1e2e"
        fg = "#cdd6f4"
        accent = "#89b4fa"
        btn_bg = "#313244"
        btn_active = "#45475a"

        # ---- Top control bar --------------------------------------------------
        top = tk.Frame(self.root, bg=bg, pady=6)
        top.pack(fill=tk.X)

        btn_kw = dict(bg=btn_bg, fg=fg, activebackground=btn_active,
                      activeforeground=fg, relief=tk.FLAT, padx=10, pady=4,
                      font=("Segoe UI", 10, "bold"))

        self.btn_prev = tk.Button(top, text="◀◀ Prev", command=self._on_prev, **btn_kw)
        self.btn_prev.pack(side=tk.LEFT, padx=(10, 2))

        self.btn_play = tk.Button(top, text="▶ Play", command=self._on_play_pause, **btn_kw)
        self.btn_play.pack(side=tk.LEFT, padx=2)

        self.btn_next = tk.Button(top, text="Next ▶▶", command=self._on_next, **btn_kw)
        self.btn_next.pack(side=tk.LEFT, padx=2)

        # Open Project / Video Button
        self.btn_open = tk.Button(top, text="📁 Open Video / Project", command=self._open_project_dialog, **btn_kw)
        self.btn_open.pack(side=tk.LEFT, padx=(10, 2))

        # Change Save Folder Button
        self.btn_save_dir = tk.Button(top, text="📂 Save Location", command=self._change_save_dir_dialog, **btn_kw)
        self.btn_save_dir.pack(side=tk.LEFT, padx=2)

        # Split & Save Button
        self.btn_split = tk.Button(top, text="🔀 Split & Save", command=self._split_dataset, **btn_kw)
        self.btn_split.pack(side=tk.LEFT, padx=2)

        # Save Frame Button
        self.btn_save = tk.Button(top, text="💾 Save (Y)", command=self._save_current, **btn_kw)
        self.btn_save.pack(side=tk.LEFT, padx=10)

        # Delete Box Button
        self.btn_delete = tk.Button(top, text="🗑️ Delete (N)", command=self._delete_box, **btn_kw)
        self.btn_delete.pack(side=tk.LEFT, padx=2)

        # Auto-Delete on Navigation Toggle Switch
        tk.Label(top, text="  Auto-Delete:", bg=bg, fg=fg, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(10, 2))
        self.toggle_delete_on_nav = ToggleSwitch(
            top, width=50, height=24, bg=bg,
            active_color="#f38ba8", inactive_color="#313244",
            handle_color="#cdd6f4", command=self._on_toggle_delete_on_nav
        )
        self.toggle_delete_on_nav.pack(side=tk.LEFT, padx=5)

        # Speed controls
        tk.Label(top, text="  Speed:", bg=bg, fg=fg, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(15, 2))

        self.btn_speed_down = tk.Button(top, text="−", command=self._speed_down, width=2, **btn_kw)
        self.btn_speed_down.pack(side=tk.LEFT, padx=2)

        self.speed_var = tk.DoubleVar(value=1.0)
        self.speed_scale = tk.Scale(
            top, from_=0.1, to=10.0, resolution=0.1,
            orient=tk.HORIZONTAL, variable=self.speed_var,
            length=160, bg=bg, fg=fg, troughcolor="#45475a",
            highlightbackground=bg, activebackground=accent,
            command=self._on_speed_change,
            font=("Segoe UI", 9),
        )
        self.speed_scale.pack(side=tk.LEFT, padx=2)

        self.btn_speed_up = tk.Button(top, text="+", command=self._speed_up, width=2, **btn_kw)
        self.btn_speed_up.pack(side=tk.LEFT, padx=2)

        self.speed_label = tk.Label(top, text="1.0x", bg=bg, fg=accent, font=("Segoe UI", 10, "bold"))
        self.speed_label.pack(side=tk.LEFT, padx=6)

        # ---- Zoom controls ----------------------------------------------------
        tk.Label(top, text="  Zoom:", bg=bg, fg=fg, font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(12, 2))

        self.btn_zoom_out = tk.Button(top, text="−", command=self._zoom_out_click, width=2, **btn_kw)
        self.btn_zoom_out.pack(side=tk.LEFT, padx=2)

        self.btn_zoom_in = tk.Button(top, text="+", command=self._zoom_in_click, width=2, **btn_kw)
        self.btn_zoom_in.pack(side=tk.LEFT, padx=2)

        self.zoom_label = tk.Label(top, text="Fit (100%)", bg=bg, fg=accent, font=("Segoe UI", 10, "bold"))
        self.zoom_label.pack(side=tk.LEFT, padx=4)

        self.btn_fit = tk.Button(top, text="⊡ Fit", command=self._reset_zoom, **btn_kw)
        self.btn_fit.pack(side=tk.LEFT, padx=2)

        self.btn_100 = tk.Button(top, text="1:1", command=self._zoom_100, **btn_kw)
        self.btn_100.pack(side=tk.LEFT, padx=2)

        # Mode: Box Annotate vs Pan
        self.btn_mode_draw = tk.Button(top, text="✏️ Box", command=lambda: self._set_interaction_mode("draw"), **btn_kw)
        self.btn_mode_draw.pack(side=tk.LEFT, padx=(10, 2))
        self.btn_mode_draw.config(bg="#89b4fa", fg="#1e1e2e")

        self.btn_mode_pan = tk.Button(top, text="✋ Pan", command=lambda: self._set_interaction_mode("pan"), **btn_kw)
        self.btn_mode_pan.pack(side=tk.LEFT, padx=2)

        # ---- Info bar ---------------------------------------------------------
        info = tk.Frame(self.root, bg=bg, pady=2)
        info.pack(fill=tk.X)

        self.frame_info_var = tk.StringVar(value="Frame: 0 / 0")
        tk.Label(info, textvariable=self.frame_info_var, bg=bg, fg=fg,
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=10)

        self.saved_info_var = tk.StringVar(value="Annotated: 0")
        tk.Label(info, textvariable=self.saved_info_var, bg=bg, fg=accent,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=10)

        self.path_info_var = tk.StringVar(value="Video: (None)  |  Save: (None)")
        tk.Label(info, textvariable=self.path_info_var, bg=bg, fg="#a6adc8",
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=15)

        self.state_label_var = tk.StringVar(value="NO VIDEO")
        tk.Label(info, textvariable=self.state_label_var, bg=bg, fg="#f38ba8",
                 font=("Segoe UI", 10, "bold")).pack(side=tk.RIGHT, padx=10)

        # ---- Middle Area (Canvas + Sidebar Split) -----------------------------
        middle_frame = tk.Frame(self.root, bg=bg)
        middle_frame.pack(fill=tk.BOTH, expand=True)

        # ---- Canvas -----------------------------------------------------------
        self.canvas = tk.Canvas(middle_frame, bg="#11111b", highlightthickness=0,
                                cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<ButtonPress-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)

        self.canvas.bind("<ButtonPress-2>", self._on_middle_press)
        self.canvas.bind("<B2-Motion>", self._on_middle_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_middle_release)

        self.canvas.bind("<ButtonPress-3>", self._on_right_press)
        self.canvas.bind("<B3-Motion>", self._on_right_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_right_release)

        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.2))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 1.0 / 1.2))
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # ---- Sidebar ----------------------------------------------------------
        sidebar = tk.Frame(middle_frame, bg="#181825", width=250)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 0))
        sidebar.pack_propagate(False)

        # Title
        tk.Label(sidebar, text="CLASSES", bg="#181825", fg=accent,
                 font=("Segoe UI", 12, "bold")).pack(pady=(10, 5))

        # Listbox for classes
        list_frame = tk.Frame(sidebar, bg="#181825")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.class_listbox = tk.Listbox(
            list_frame, bg=btn_bg, fg=fg, selectbackground=accent,
            selectforeground="#1e1e2e", highlightthickness=0,
            font=("Segoe UI", 10), relief=tk.FLAT
        )
        self.class_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.class_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.class_listbox.config(yscrollcommand=scrollbar.set)

        self.class_listbox.bind("<<ListboxSelect>>", self._on_class_listbox_select)

        # Editor Section
        edit_frame = tk.LabelFrame(sidebar, text="Edit Classes", bg="#181825", fg=fg,
                                   font=("Segoe UI", 9, "bold"), labelanchor=tk.N, relief=tk.GROOVE)
        edit_frame.pack(fill=tk.X, padx=10, pady=(5, 10))

        tk.Label(edit_frame, text="ID:", bg="#181825", fg=fg, font=("Segoe UI", 9)).grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
        self.entry_class_id = tk.Entry(edit_frame, bg=btn_bg, fg=fg, insertbackground=fg, width=5, font=("Segoe UI", 9))
        self.entry_class_id.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)

        tk.Label(edit_frame, text="Name:", bg="#181825", fg=fg, font=("Segoe UI", 9)).grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
        self.entry_class_name = tk.Entry(edit_frame, bg=btn_bg, fg=fg, insertbackground=fg, width=15, font=("Segoe UI", 9))
        self.entry_class_name.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)

        btn_container = tk.Frame(edit_frame, bg="#181825")
        btn_container.grid(row=2, column=0, columnspan=2, pady=5)

        sidebar_btn_kw = dict(bg=btn_bg, fg=fg, activebackground=btn_active,
                              activeforeground=fg, relief=tk.FLAT, font=("Segoe UI", 9, "bold"))

        self.btn_add_class = tk.Button(btn_container, text="Add", command=self._add_class, width=6, **sidebar_btn_kw)
        self.btn_add_class.pack(side=tk.LEFT, padx=3)

        self.btn_rename_class = tk.Button(btn_container, text="Rename", command=self._rename_class, width=7, **sidebar_btn_kw)
        self.btn_rename_class.pack(side=tk.LEFT, padx=3)

        self.btn_del_class = tk.Button(btn_container, text="Delete", command=self._delete_class, width=6, **sidebar_btn_kw)
        self.btn_del_class.pack(side=tk.LEFT, padx=3)

        # Shortcut Info
        tk.Label(sidebar, text="Hotkeys:\n0-9: Select class\nY: Save | N: Delete\nScroll: Zoom in/out\nMid/Right drag: Pan\nShift+Drag: Pan\nF: Reset to Fit",
                 bg="#181825", fg="#a6adc8", font=("Segoe UI", 9), justify=tk.CENTER).pack(pady=(0, 10))

        # Populate class listbox initially
        self._update_class_listbox()

        # ---- Status bar -------------------------------------------------------
        status = tk.Frame(self.root, bg="#181825", pady=4)
        status.pack(fill=tk.X, side=tk.BOTTOM)

        self.message_var = tk.StringVar(value="Starting...")
        tk.Label(status, textvariable=self.message_var, bg="#181825", fg=fg,
                 font=("Segoe UI", 10), anchor=tk.W).pack(fill=tk.X, padx=10)

        # ---- Key bindings -----------------------------------------------------
        self.root.bind("<Key-y>", lambda e: not self._is_entry_focused() and self._save_current())
        self.root.bind("<Key-Y>", lambda e: not self._is_entry_focused() and self._save_current())
        self.root.bind("<Key-s>", lambda e: not self._is_entry_focused() and self._skip_frame())
        self.root.bind("<Key-S>", lambda e: not self._is_entry_focused() and self._skip_frame())
        self.root.bind("<Key-n>", lambda e: not self._is_entry_focused() and self._delete_box())
        self.root.bind("<Key-N>", lambda e: not self._is_entry_focused() and self._delete_box())
        self.root.bind("<space>", lambda e: not self._is_entry_focused() and self._on_play_pause())
        self.root.bind("<Left>", lambda e: not self._is_entry_focused() and self._on_prev())
        self.root.bind("<Right>", lambda e: not self._is_entry_focused() and self._on_next())
        self.root.bind("<Key-a>", lambda e: not self._is_entry_focused() and self._on_prev())
        self.root.bind("<Key-d>", lambda e: not self._is_entry_focused() and self._on_next())
        self.root.bind("<Key-Delete>", lambda e: not self._is_entry_focused() and self._delete_box())

        # Zoom hotkeys
        self.root.bind("<Key-plus>", lambda e: self._on_zoom_in_key())
        self.root.bind("<Key-equal>", lambda e: self._on_zoom_in_key())
        self.root.bind("<KP_Add>", lambda e: self._on_zoom_in_key())
        self.root.bind("<Key-minus>", lambda e: self._on_zoom_out_key())
        self.root.bind("<Key-underscore>", lambda e: self._on_zoom_out_key())
        self.root.bind("<KP_Subtract>", lambda e: self._on_zoom_out_key())
        self.root.bind("<Key-f>", lambda e: self._on_fit_key())
        self.root.bind("<Key-F>", lambda e: self._on_fit_key())

        # Bind 0-9 hotkeys
        for i in range(10):
            self.root.bind(f"<Key-{i}>", lambda e, num=i: not self._is_entry_focused() and self._on_num_key(num))

        # Right-click context menu
        self.ctx_menu = tk.Menu(self.root, tearoff=0,
                                bg=btn_bg, fg=fg, activebackground=accent,
                                activeforeground="#1e1e2e",
                                font=("Segoe UI", 10))
        self.ctx_menu.add_command(label="Delete Box", command=self._delete_box)
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(label="Set Box Size...", command=self._set_box_size_dialog)

    # ===================================================================
    # Loading existing annotations (CVAT Persistence)
    # ===================================================================
    def _load_existing_annotations(self):
        if not self.dataset or not self.video_path:
            return
        labels_dir = self.dataset.labels_dir
        if not labels_dir.exists():
            return

        video_stem = Path(self.video_path).stem
        if not video_stem:
            return
        search_pattern = f"{video_stem}_frame_*.txt"
        
        # Scan raw labels, train, val, and test subdirectories
        paths = []
        paths.extend(labels_dir.glob(search_pattern))
        paths.extend((labels_dir / "train").glob(search_pattern))
        paths.extend((labels_dir / "val").glob(search_pattern))
        paths.extend((labels_dir / "test").glob(search_pattern))

        for p in paths:
            try:
                frame_idx = int(p.stem.split("_")[-1])
                lines = p.read_text(encoding="utf-8").strip().splitlines()
                if lines:
                    parts = lines[0].split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:5])
                        
                        # Convert normalized back to absolute xyxy
                        x1 = (xc - bw / 2) * self.video_w
                        y1 = (yc - bh / 2) * self.video_h
                        x2 = (xc + bw / 2) * self.video_w
                        y2 = (yc + bh / 2) * self.video_h
                        
                        self.annotations[frame_idx] = {
                            "box": [x1, y1, x2, y2],
                            "class_id": class_id,
                            "file_path": p  # Store reference path for correct overwrite/delete
                        }
            except Exception:
                pass

    # ===================================================================
    # Deferred first display
    # ===================================================================
    def _initial_display(self):
        self._display_current_frame()
        if self.cap is None:
            self.message_var.set("Please select a video file and save folder to begin annotating.")
            self._open_project_dialog(is_startup=True)
        else:
            self.message_var.set("First frame frozen. Draw a box around the Job, then press Y or Play.")

    # ===================================================================
    # Frame reading & caching
    # ===================================================================
    def _read_frame(self, idx):
        """Read frame at *idx* into cache and set as current. Returns True on success."""
        if self.cap is None or not self.cap.isOpened():
            return False

        if idx < 0 or (self.total_frames and idx >= self.total_frames):
            return False

        if idx in self.frame_cache:
            self.current_frame_idx = idx
            self.current_display_frame = self.frame_cache[idx]
            return True

        # Seek only if it's not the next sequential frame (OpenCV defaults to sequential)
        if idx != self.cap_next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.cap_next_idx = idx

        ok, frame = self.cap.read()
        if not ok:
            return False

        self.cap_next_idx += 1
        self.frame_cache[idx] = frame.copy()
        self.current_frame_idx = idx
        self.current_display_frame = frame.copy()
        return True

    # ===================================================================
    # ===================================================================
    # Display & Zoom/Pan Rendering
    # ===================================================================
    def _display_current_frame(self):
        """Render current frame + active box onto the canvas with Zoom & Pan."""
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            cw = 800
            ch = 600

        self.canvas.delete("all")

        if self.current_display_frame is None:
            # Display dark placeholder screen
            frame = np.zeros((self.video_h, self.video_w, 3), dtype=np.uint8)
            cv2.putText(frame, "No Video Loaded", (max(10, self.video_w // 2 - 140), self.video_h // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.putText(frame, "Click 'Open Video / Project' or click here to start",
                        (max(10, self.video_w // 2 - 240), self.video_h // 2 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self._photo)

            self.frame_info_var.set("Frame: 0 / 0")
            self.saved_info_var.set("Annotated: 0")
            self.state_label_var.set("NO VIDEO")
            return

        frame = self.current_display_frame
        ih, iw = frame.shape[:2]

        fit_scale = min(cw / iw, ch / ih)
        total_scale = fit_scale * self.zoom_factor
        self._total_scale = total_scale

        c_left = cw / 2.0 - self.pan_x * total_scale
        c_top = ch / 2.0 - self.pan_y * total_scale
        self._c_left = c_left
        self._c_top = c_top

        # Keep legacy offset/scale variables in sync
        self._scale_x = 1.0 / total_scale if total_scale > 0 else 1.0
        self._scale_y = 1.0 / total_scale if total_scale > 0 else 1.0
        self._offset_x = c_left
        self._offset_y = c_top

        # Visible frame bounds on canvas [0, cw] x [0, ch]
        crop_fx1 = (0.0 - c_left) / total_scale
        crop_fy1 = (0.0 - c_top) / total_scale
        crop_fx2 = (float(cw) - c_left) / total_scale
        crop_fy2 = (float(ch) - c_top) / total_scale

        src_x1 = max(0.0, min(float(iw), crop_fx1))
        src_y1 = max(0.0, min(float(ih), crop_fy1))
        src_x2 = max(0.0, min(float(iw), crop_fx2))
        src_y2 = max(0.0, min(float(ih), crop_fy2))

        # Render visible portion of frame
        if src_x2 > src_x1 and src_y2 > src_y1:
            ix1 = int(np.floor(src_x1))
            iy1 = int(np.floor(src_y1))
            ix2 = int(np.ceil(src_x2))
            iy2 = int(np.ceil(src_y2))
            ix1 = max(0, min(iw - 1, ix1))
            iy1 = max(0, min(ih - 1, iy1))
            ix2 = max(ix1 + 1, min(iw, ix2))
            iy2 = max(iy1 + 1, min(ih, iy2))

            dst_cx1 = int(round(c_left + ix1 * total_scale))
            dst_cy1 = int(round(c_top + iy1 * total_scale))
            dst_cx2 = int(round(c_left + ix2 * total_scale))
            dst_cy2 = int(round(c_top + iy2 * total_scale))
            dst_w = max(1, dst_cx2 - dst_cx1)
            dst_h = max(1, dst_cy2 - dst_cy1)

            crop = frame[iy1:iy2, ix1:ix2]
            interp = cv2.INTER_LINEAR if total_scale >= 1.0 else cv2.INTER_AREA
            resized = cv2.resize(crop, (dst_w, dst_h), interpolation=interp)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.canvas.create_image(dst_cx1, dst_cy1, anchor=tk.NW, image=self._photo)

        # Draw active annotation box crisp on top
        if self.active_box is not None:
            bx1, by1, bx2, by2 = self.active_box
            cbx1 = c_left + bx1 * total_scale
            cby1 = c_top + by1 * total_scale
            cbx2 = c_left + bx2 * total_scale
            cby2 = c_top + by2 * total_scale

            # Cyan box border
            self.canvas.create_rectangle(cbx1, cby1, cbx2, cby2, outline="#00ffff", width=2)

            # Corner handles for clean visual feedback
            handle_sz = 3
            for hx, hy in [(cbx1, cby1), (cbx2, cby1), (cbx1, cby2), (cbx2, cby2)]:
                self.canvas.create_rectangle(hx - handle_sz, hy - handle_sz,
                                             hx + handle_sz, hy + handle_sz,
                                             fill="#00ffff", outline="#11111b")

            # Label badge
            label_text = f" {self.active_class_name} "
            lbl_y = cby1 - 10 if cby1 >= 22 else cby1 + 14
            text_w = max(40, len(label_text) * 8 + 8)
            self.canvas.create_rectangle(cbx1, lbl_y - 8, cbx1 + text_w, lbl_y + 8,
                                         fill="#181825", outline="#00ffff", width=1)
            self.canvas.create_text(cbx1 + 4, lbl_y, text=label_text,
                                    fill="#00ffff", font=("Segoe UI", 9, "bold"), anchor=tk.W)

        # Update info labels
        if self.total_frames > 0:
            self.frame_info_var.set(f"Frame: {self.current_frame_idx + 1} / {self.total_frames}")
        else:
            self.frame_info_var.set("Frame: 0 / 0")

        self.saved_info_var.set(f"Annotated: {len(self.annotations)}")
        self.state_label_var.set(self.state.upper() if self.cap else "NO VIDEO")

        # Update zoom label in UI
        if hasattr(self, 'zoom_label'):
            if abs(self.zoom_factor - 1.0) < 0.02:
                self.zoom_label.config(text="Fit (100%)")
            else:
                self.zoom_label.config(text=f"{int(round(self.zoom_factor * 100))}%")

    def _fit_image(self, img, max_w, max_h):
        """Scale PIL image to fit within max_w x max_h keeping aspect ratio."""
        w, h = img.size
        if w <= 0 or h <= 0 or max_w <= 0 or max_h <= 0:
            return img
        scale = min(max_w / w, max_h / h)
        if scale > 0:
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            img = img.resize((new_w, new_h), Image.LANCZOS)
        return img

    # ===================================================================
    # Coordinate mapping (canvas ↔ frame)
    # ===================================================================
    def _canvas_to_frame(self, cx, cy):
        """Convert canvas pixel coords to original frame coords."""
        if not hasattr(self, '_total_scale') or self._total_scale <= 0:
            return 0.0, 0.0
        fx = (cx - self._c_left) / self._total_scale
        fy = (cy - self._c_top) / self._total_scale
        return fx, fy

    def _frame_to_canvas(self, fx, fy):
        """Convert original frame coords to canvas pixel coords."""
        cx = self._c_left + fx * self._total_scale
        cy = self._c_top + fy * self._total_scale
        return cx, cy

    def _point_in_box(self, fx, fy):
        """Check if frame coords (fx, fy) are inside self.active_box."""
        if self.active_box is None:
            return False
        x1, y1, x2, y2 = self.active_box
        return min(x1, x2) <= fx <= max(x1, x2) and min(y1, y2) <= fy <= max(y1, y2)

    # ===================================================================
    # Zoom & Pan Actions
    # ===================================================================
    def _zoom_at(self, cx, cy, factor):
        """Zoom in or out centered at canvas coordinate (cx, cy)."""
        if self.cap is None or self.current_display_frame is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1 or self.video_w <= 0 or self.video_h <= 0:
            return

        fit_scale = min(cw / self.video_w, ch / self.video_h)
        old_total_scale = fit_scale * self.zoom_factor
        if old_total_scale <= 0:
            return

        # Frame coordinate under cursor
        fx = self.pan_x + (cx - cw / 2.0) / old_total_scale
        fy = self.pan_y + (cy - ch / 2.0) / old_total_scale

        new_zoom = max(0.2, min(25.0, self.zoom_factor * factor))
        new_total_scale = fit_scale * new_zoom

        # Update pan_x, pan_y to keep fx, fy anchored at cx, cy
        self.pan_x = fx - (cx - cw / 2.0) / new_total_scale
        self.pan_y = fy - (cy - ch / 2.0) / new_total_scale
        self.zoom_factor = new_zoom
        self._constrain_pan()

        self._display_current_frame()
        self.message_var.set(f"Zoom: {int(round(self.zoom_factor * 100))}%. Scroll to zoom, Middle/Right drag to pan.")

    def _reset_zoom(self):
        """Reset zoom to fit the canvas completely."""
        self.zoom_factor = 1.0
        self.pan_x = self.video_w / 2.0
        self.pan_y = self.video_h / 2.0
        self._display_current_frame()
        self.message_var.set("Zoom reset to Fit.")

    def _zoom_100(self):
        """Set zoom to 1:1 original video pixel resolution."""
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1 or self.video_w <= 0 or self.video_h <= 0:
            return
        fit_scale = min(cw / self.video_w, ch / self.video_h)
        if fit_scale > 0:
            self.zoom_factor = 1.0 / fit_scale
            self.pan_x = self.video_w / 2.0
            self.pan_y = self.video_h / 2.0
            self._display_current_frame()
            self.message_var.set("Zoom: 1:1 (original pixel size).")

    def _zoom_in_click(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        self._zoom_at(cw // 2, ch // 2, 1.25)

    def _zoom_out_click(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        self._zoom_at(cw // 2, ch // 2, 1.0 / 1.25)

    def _constrain_pan(self):
        """Prevent panning so far that the frame is lost."""
        margin_x = self.video_w * 0.8
        margin_y = self.video_h * 0.8
        self.pan_x = max(-margin_x, min(self.video_w + margin_x, self.pan_x))
        self.pan_y = max(-margin_y, min(self.video_h + margin_y, self.pan_y))

    def _set_interaction_mode(self, mode):
        """Toggle between 'draw' and 'pan' modes."""
        self.interaction_mode = mode
        if mode == "draw":
            self.btn_mode_draw.config(bg="#89b4fa", fg="#1e1e2e")
            self.btn_mode_pan.config(bg="#313244", fg="#cdd6f4")
            self.message_var.set("Mode: Box Annotate (Drag mouse to draw or move box).")
        else:
            self.btn_mode_draw.config(bg="#313244", fg="#cdd6f4")
            self.btn_mode_pan.config(bg="#89b4fa", fg="#1e1e2e")
            self.message_var.set("Mode: Pan (Drag mouse to pan zoomed video).")
        self._update_canvas_cursor()

    def _update_canvas_cursor(self):
        if self.interaction_mode == "pan":
            self.canvas.config(cursor="fleur")
        else:
            self.canvas.config(cursor="crosshair")

    def _on_canvas_configure(self, event):
        """Debounced canvas resize handler."""
        if hasattr(self, '_resize_job') and self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(40, self._do_canvas_resize)

    def _do_canvas_resize(self):
        self._resize_job = None
        self._display_current_frame()

    def _on_mouse_wheel(self, event):
        """Mouse wheel zooming centered at mouse pointer."""
        if self.cap is None or self.current_display_frame is None:
            return
        if event.delta > 0:
            factor = 1.2
        elif event.delta < 0:
            factor = 1.0 / 1.2
        else:
            return
        self._zoom_at(event.x, event.y, factor)

    def _is_entry_focused(self):
        """Check if user is currently typing in an Entry widget."""
        w = self.root.focus_get()
        return isinstance(w, (tk.Entry, tk.Text))

    def _on_zoom_in_key(self):
        if self._is_entry_focused(): return
        self._zoom_in_click()

    def _on_zoom_out_key(self):
        if self._is_entry_focused(): return
        self._zoom_out_click()

    def _on_fit_key(self):
        if self._is_entry_focused(): return
        self._reset_zoom()

    # ===================================================================
    # Mouse handlers (Pan & Box Drawing)
    # ===================================================================
    def _on_left_press(self, event):
        if self.cap is None or self.current_display_frame is None:
            self._open_project_dialog()
            return

        # Check if Pan mode is active or Shift key is held
        is_shift = bool(event.state & 0x0001)
        if self.interaction_mode == "pan" or is_shift:
            self.mouse_mode = "pan"
            self._pan_start = (event.x, event.y)
            self.canvas.config(cursor="fleur")
            return

        fx, fy = self._canvas_to_frame(event.x, event.y)

        if self.active_box is not None and self._point_in_box(fx, fy):
            # Drag existing box
            self.mouse_mode = "drag"
            self.drag_offset = (fx - self.active_box[0], fy - self.active_box[1])
        else:
            # Draw new box
            self.mouse_mode = "draw"
            self.draw_start = (fx, fy)

    def _on_left_drag(self, event):
        if self.current_display_frame is None:
            return

        if self.mouse_mode == "pan":
            step_dx = event.x - self._pan_start[0]
            step_dy = event.y - self._pan_start[1]
            self._pan_start = (event.x, event.y)
            if hasattr(self, '_total_scale') and self._total_scale > 0:
                self.pan_x -= step_dx / self._total_scale
                self.pan_y -= step_dy / self._total_scale
                self._constrain_pan()
                self._display_current_frame()
            return

        fx, fy = self._canvas_to_frame(event.x, event.y)

        if self.mouse_mode == "drag" and self.active_box is not None:
            w = self.active_box[2] - self.active_box[0]
            h = self.active_box[3] - self.active_box[1]
            new_x1 = fx - self.drag_offset[0]
            new_y1 = fy - self.drag_offset[1]
            self.active_box = [new_x1, new_y1, new_x1 + w, new_y1 + h]
            self._display_current_frame()

        elif self.mouse_mode == "draw":
            sx, sy = self.draw_start
            self.active_box = [min(sx, fx), min(sy, fy), max(sx, fx), max(sy, fy)]
            self._display_current_frame()

    def _on_left_release(self, event):
        if self.current_display_frame is None:
            return

        if self.mouse_mode == "pan":
            self.mouse_mode = None
            self._update_canvas_cursor()
            return

        fx, fy = self._canvas_to_frame(event.x, event.y)

        if self.mouse_mode == "draw":
            sx, sy = self.draw_start
            box = [min(sx, fx), min(sy, fy), max(sx, fx), max(sy, fy)]
            w = box[2] - box[0]
            h = box[3] - box[1]
            if w > 5 and h > 5:
                self.active_box = box
                self.default_box_size = (w, h)
                self._save_frame_data()
            else:
                # Tiny click — if we have a default size, place box centered
                if self.default_box_size is not None:
                    dw, dh = self.default_box_size
                    self.active_box = [fx - dw/2, fy - dh/2, fx + dw/2, fy + dh/2]
                    self._save_frame_data()

        elif self.mouse_mode == "drag":
            self._save_frame_data()

        self.mouse_mode = None
        self._display_current_frame()

    # Middle-mouse panning
    def _on_middle_press(self, event):
        self._pan_start = (event.x, event.y)
        self.canvas.config(cursor="fleur")

    def _on_middle_drag(self, event):
        if self.cap is None or self.current_display_frame is None:
            return
        step_dx = event.x - self._pan_start[0]
        step_dy = event.y - self._pan_start[1]
        self._pan_start = (event.x, event.y)
        if hasattr(self, '_total_scale') and self._total_scale > 0:
            self.pan_x -= step_dx / self._total_scale
            self.pan_y -= step_dy / self._total_scale
            self._constrain_pan()
            self._display_current_frame()

    def _on_middle_release(self, event):
        self._update_canvas_cursor()

    # Right-mouse panning & context menu
    def _on_right_press(self, event):
        self._rclick_start = (event.x, event.y)
        self._rclick_moved = False
        self._pan_start = (event.x, event.y)

    def _on_right_drag(self, event):
        if self.cap is None or self.current_display_frame is None:
            return
        dx = event.x - self._rclick_start[0]
        dy = event.y - self._rclick_start[1]
        if not self._rclick_moved and (abs(dx) > 3 or abs(dy) > 3):
            self._rclick_moved = True

        if self._rclick_moved:
            step_dx = event.x - self._pan_start[0]
            step_dy = event.y - self._pan_start[1]
            self._pan_start = (event.x, event.y)
            if hasattr(self, '_total_scale') and self._total_scale > 0:
                self.pan_x -= step_dx / self._total_scale
                self.pan_y -= step_dy / self._total_scale
                self._constrain_pan()
                self._display_current_frame()

    def _on_right_release(self, event):
        if not self._rclick_moved:
            # Clicked without dragging: open context menu if inside box
            self._on_right_click(event)
        self._rclick_moved = False

    def _on_right_click(self, event):
        if self.cap is None or self.current_display_frame is None:
            return
        fx, fy = self._canvas_to_frame(event.x, event.y)
        if self.active_box is not None and self._point_in_box(fx, fy):
            try:
                self.ctx_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.ctx_menu.grab_release()

    # ===================================================================
    # Context menu actions
    # ===================================================================
    def _delete_box(self):
        """Remove the active box from the current frame and delete label files."""
        self.active_box = None
        
        if not self.dataset or not self.video_path:
            if self.current_frame_idx in self.annotations:
                del self.annotations[self.current_frame_idx]
            self._display_current_frame()
            return

        # If we have stored file path in annotations dictionary, delete it from there
        ann = self.annotations.get(self.current_frame_idx)
        if ann and "file_path" in ann:
            lbl_path = ann["file_path"]
            img_path = self.dataset.images_dir / lbl_path.parent.name / f"{lbl_path.stem}.jpg"
            if img_path.exists():
                img_path.unlink()
            elif (self.dataset.images_dir / f"{lbl_path.stem}.jpg").exists():
                (self.dataset.images_dir / f"{lbl_path.stem}.jpg").unlink()
            if lbl_path.exists():
                lbl_path.unlink()
        else:
            # Fallback to current video stem name in raw folders
            video_stem = Path(self.video_path).stem
            stem = f"{video_stem}_frame_{self.current_frame_idx:06d}"
            img_path = self.dataset.images_dir / f"{stem}.jpg"
            lbl_path = self.dataset.labels_dir / f"{stem}.txt"
            if img_path.exists():
                img_path.unlink()
            if lbl_path.exists():
                lbl_path.unlink()

        if self.current_frame_idx in self.annotations:
            del self.annotations[self.current_frame_idx]

        self.message_var.set("Box and saved annotation deleted.")
        self._display_current_frame()

    def _on_toggle_delete_on_nav(self, is_on):
        if is_on:
            self.message_var.set("Auto-Delete ON: Navigating will delete annotations.")
            self._delete_box()
        else:
            self.message_var.set("Auto-Delete OFF.")

    def _set_box_size_dialog(self):
        """Open a dialog to set custom box size (width x height in pixels)."""
        current_w = int(self.default_box_size[0]) if self.default_box_size else 100
        current_h = int(self.default_box_size[1]) if self.default_box_size else 100

        dialog = tk.Toplevel(self.root)
        dialog.title("Set Box Size")
        dialog.configure(bg="#1e1e2e")
        dialog.geometry("300x180")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        fg = "#cdd6f4"
        bg = "#1e1e2e"
        entry_bg = "#313244"

        tk.Label(dialog, text="Box Width (pixels):", bg=bg, fg=fg,
                 font=("Segoe UI", 11)).pack(pady=(15, 2))
        w_var = tk.StringVar(value=str(current_w))
        w_entry = tk.Entry(dialog, textvariable=w_var, bg=entry_bg, fg=fg,
                           insertbackground=fg, font=("Segoe UI", 11), width=10)
        w_entry.pack()

        tk.Label(dialog, text="Box Height (pixels):", bg=bg, fg=fg,
                 font=("Segoe UI", 11)).pack(pady=(10, 2))
        h_var = tk.StringVar(value=str(current_h))
        h_entry = tk.Entry(dialog, textvariable=h_var, bg=entry_bg, fg=fg,
                           insertbackground=fg, font=("Segoe UI", 11), width=10)
        h_entry.pack()

        def apply():
            try:
                new_w = int(w_var.get())
                new_h = int(h_var.get())
                if new_w > 0 and new_h > 0:
                    self.default_box_size = (new_w, new_h)
                    # Resize current box if one exists
                    if self.active_box is not None:
                        cx = (self.active_box[0] + self.active_box[2]) / 2
                        cy = (self.active_box[1] + self.active_box[3]) / 2
                        self.active_box = [cx - new_w/2, cy - new_h/2,
                                           cx + new_w/2, cy + new_h/2]
                        self._save_frame_data()
                    self.message_var.set(f"Default box size set to {new_w}×{new_h}. Size retained for future frames.")
                    self._display_current_frame()
            except ValueError:
                pass
            dialog.destroy()

        tk.Button(dialog, text="Apply", command=apply,
                  bg="#89b4fa", fg="#1e1e2e", font=("Segoe UI", 10, "bold"),
                  relief=tk.FLAT, padx=20, pady=4).pack(pady=12)

        w_entry.focus_set()
        w_entry.select_range(0, tk.END)

    # ===================================================================
    # Playback controls
    # ===================================================================
    def _on_play_pause(self):
        if self.cap is None:
            self.message_var.set("Please open a video first.")
            return

        if self.state == self.STATE_FROZEN:
            self.state = self.STATE_PLAYING
            self.btn_play.config(text="⏸ Pause")
            self.message_var.set("Playing...")
            self._play_tick()
        elif self.state == self.STATE_PLAYING:
            self.state = self.STATE_PAUSED
            self.btn_play.config(text="▶ Play")
            if self.after_id:
                self.root.after_cancel(self.after_id)
                self.after_id = None
            self.message_var.set("Paused. Use Arrow keys to step or Space to resume.")
        elif self.state == self.STATE_PAUSED:
            self.state = self.STATE_PLAYING
            self.btn_play.config(text="⏸ Pause")
            self.message_var.set("Playing...")
            self._play_tick()
        elif self.state == self.STATE_ENDED:
            self.message_var.set("Video has ended.")

    def _play_tick(self):
        """Advance one frame during playback."""
        if self.state != self.STATE_PLAYING:
            return

        next_idx = self.current_frame_idx + 1

        if not self._read_frame(next_idx):
            self.state = self.STATE_ENDED
            self.btn_play.config(text="▶ Play")
            self.message_var.set("Video ended.")
            self._display_current_frame()
            # Prompt completion split dialog
            self.root.after(100, self._prompt_completion_split)
            return

        # Load annotation from next frame if it exists
        if next_idx in self.annotations:
            self.active_box = list(self.annotations[next_idx]["box"])
            self._update_active_class(self.annotations[next_idx].get("class_id", 0))
        # else: active_box remains sticky (keeps previous position)

        # Auto-save or delete frame based on toggle switch
        if self.toggle_delete_on_nav.get():
            self._delete_box()
        else:
            if self.active_box is not None:
                self._save_frame_data()

        self._display_current_frame()

        delay_ms = max(1, int((1000.0 / self.video_fps) / self.speed_factor))
        self.after_id = self.root.after(delay_ms, self._play_tick)

    def _on_prev(self):
        """Step one frame backward."""
        if self.state == self.STATE_PLAYING:
            self._on_play_pause()

        prev_idx = self.current_frame_idx - 1
        if prev_idx < 0:
            self.message_var.set("Already at the first frame.")
            return

        if not self._read_frame(prev_idx):
            self.message_var.set("Cannot read previous frame.")
            return

        # Load annotation from previous frame if it exists
        if prev_idx in self.annotations:
            self.active_box = list(self.annotations[prev_idx]["box"])
            self._update_active_class(self.annotations[prev_idx].get("class_id", 0))
        # else: active_box remains sticky (keeps previous position)

        # Auto-save or delete frame based on toggle switch
        if self.toggle_delete_on_nav.get():
            self._delete_box()
        else:
            if self.active_box is not None:
                self._save_frame_data()

        if self.state == self.STATE_FROZEN:
            self.state = self.STATE_PAUSED

        self._display_current_frame()
        self.message_var.set(f"Frame {prev_idx + 1}. Arrow keys to navigate, Y to save.")

    def _on_next(self):
        """Step one frame forward."""
        if self.state == self.STATE_PLAYING:
            self._on_play_pause()

        next_idx = self.current_frame_idx + 1
        if not self._read_frame(next_idx):
            self.message_var.set("End of video reached.")
            self.state = self.STATE_ENDED
            self._display_current_frame()
            return

        # Load annotation from next frame if it exists
        if next_idx in self.annotations:
            self.active_box = list(self.annotations[next_idx]["box"])
            self._update_active_class(self.annotations[next_idx].get("class_id", 0))
        # else: active_box remains sticky (keeps previous position)

        # Auto-save or delete frame based on toggle switch
        if self.toggle_delete_on_nav.get():
            self._delete_box()
        else:
            if self.active_box is not None:
                self._save_frame_data()

        if self.state == self.STATE_FROZEN:
            self.state = self.STATE_PAUSED

        self._display_current_frame()
        self.message_var.set(f"Frame {next_idx + 1}. Arrow keys to navigate, Y to save.")

    # ===================================================================
    # Speed controls
    # ===================================================================
    def _speed_down(self):
        new_speed = max(0.1, round(self.speed_factor - 0.1, 1))
        self.speed_factor = new_speed
        self.speed_var.set(new_speed)
        self.speed_label.config(text=f"{new_speed:.1f}x")

    def _speed_up(self):
        new_speed = min(10.0, round(self.speed_factor + 0.1, 1))
        self.speed_factor = new_speed
        self.speed_var.set(new_speed)
        self.speed_label.config(text=f"{new_speed:.1f}x")

    def _on_speed_change(self, val):
        self.speed_factor = float(val)
        self.speed_label.config(text=f"{self.speed_factor:.1f}x")

    # ===================================================================
    # Save & Skip Management
    # ===================================================================
    def _save_current(self):
        """Explicit save command (triggered by button or 'Y')."""
        if not self.dataset or not self.video_path or self.cap is None:
            self.message_var.set("Please open a video and select save location first.")
            self._open_project_dialog()
            return
        if self.active_box is None:
            self.message_var.set("No box to save. Draw a box first.")
            return
        self._save_frame_data()
        self.message_var.set(f"Frame {self.current_frame_idx + 1} annotation saved.")
        self._display_current_frame()

    def _save_frame_data(self):
        """Queue the frame JPG and YOLO TXT to background thread for writing."""
        if not self.dataset or not self.video_path or self.active_box is None or self.current_display_frame is None:
            return

        frame = self.current_display_frame.copy()  # copy to prevent race conditions on thread
        x1, y1, x2, y2 = map(float, self.active_box)

        # Keep box in image bounds
        x1 = max(0.0, min(x1, float(self.video_w - 1)))
        x2 = max(0.0, min(x2, float(self.video_w - 1)))
        y1 = max(0.0, min(y1, float(self.video_h - 1)))
        y2 = max(0.0, min(y2, float(self.video_h - 1)))

        if x2 <= x1 or y2 <= y1:
            return

        # Normalized coordinates for YOLO format
        xc = ((x1 + x2) / 2.0) / self.video_w
        yc = ((y1 + y2) / 2.0) / self.video_h
        bw = (x2 - x1) / self.video_w
        bh = (y2 - y1) / self.video_h

        video_stem = Path(self.video_path).stem
        stem = f"{video_stem}_frame_{self.current_frame_idx:06d}"

        # If we previously loaded it from train/val/test folders, overwrite it there!
        ann = self.annotations.get(self.current_frame_idx)
        if ann and "file_path" in ann:
            label_path = ann["file_path"]
            image_path = self.dataset.images_dir / label_path.parent.name / f"{stem}.jpg"
            # Fallback if image wasn't split yet
            if not image_path.exists() and (self.dataset.images_dir / f"{stem}.jpg").exists():
                image_path = self.dataset.images_dir / f"{stem}.jpg"
        else:
            image_path = self.dataset.images_dir / f"{stem}.jpg"
            label_path = self.dataset.labels_dir / f"{stem}.txt"

        # Update in-memory dictionary immediately
        self.annotations[self.current_frame_idx] = {
            "box": list(self.active_box),
            "class_id": self.active_class_id,
            "file_path": label_path
        }

        # Put write task in background queue
        content = f"{self.active_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
        self.save_queue.put((image_path, frame, label_path, content))

    def _open_video_dialog(self):
        """Shortcut to project selection dialog."""
        self._open_project_dialog()

    def _open_project_dialog(self, is_startup=False):
        """Modal dialog allowing the user to select video file and annotation save directory."""
        from tkinter import filedialog

        dlg = tk.Toplevel(self.root)
        dlg.title("Select Video & Save Location")
        dlg.configure(bg="#1e1e2e")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        # Center over root window
        rw = 640
        rh = 280
        rx = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - rw) // 2)
        ry = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - rh) // 2)
        dlg.geometry(f"{rw}x{rh}+{rx}+{ry}")

        # Header
        header_frame = tk.Frame(dlg, bg="#1e1e2e", padx=20, pady=12)
        header_frame.pack(fill=tk.X)

        tk.Label(
            header_frame,
            text="Project Setup — Define Locations",
            font=("Segoe UI", 13, "bold"),
            bg="#1e1e2e",
            fg="#89b4fa"
        ).pack(anchor=tk.W)

        tk.Label(
            header_frame,
            text="Choose your input video and the folder where annotations (YOLO format) will be saved:",
            font=("Segoe UI", 9),
            bg="#1e1e2e",
            fg="#cdd6f4"
        ).pack(anchor=tk.W, pady=(2, 0))

        content_frame = tk.Frame(dlg, bg="#181825", padx=20, pady=15, relief=tk.GROOVE, bd=1)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)

        # 1. Video Path Row
        tk.Label(content_frame, text="Video File:", bg="#181825", fg="#cdd6f4", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky=tk.W, pady=6)
        
        video_var = tk.StringVar(value=self.video_path or "")
        entry_video = tk.Entry(content_frame, textvariable=video_var, width=42, bg="#313244", fg="#cdd6f4",
                               insertbackground="#cdd6f4", font=("Segoe UI", 9), relief=tk.FLAT)
        entry_video.grid(row=0, column=1, padx=8, pady=6, sticky=tk.W+tk.E)

        # 2. Save Directory Row
        tk.Label(content_frame, text="Save Folder:", bg="#181825", fg="#cdd6f4", font=("Segoe UI", 10, "bold")).grid(row=1, column=0, sticky=tk.W, pady=6)

        save_var = tk.StringVar(value=str(self.dataset.dataset_dir) if self.dataset else "")
        entry_save = tk.Entry(content_frame, textvariable=save_var, width=42, bg="#313244", fg="#cdd6f4",
                              insertbackground="#cdd6f4", font=("Segoe UI", 9), relief=tk.FLAT)
        entry_save.grid(row=1, column=1, padx=8, pady=6, sticky=tk.W+tk.E)

        def browse_video():
            path = filedialog.askopenfilename(
                parent=dlg,
                title="Select Video File",
                filetypes=[
                    ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm *.flv *.m4v"),
                    ("All files", "*.*")
                ]
            )
            if path:
                video_var.set(path)
                # Auto-suggest dataset directory next to video if save folder is empty
                if not save_var.get().strip():
                    suggested = Path(path).parent / f"{Path(path).stem}_dataset"
                    save_var.set(str(suggested))

        def browse_save():
            dir_path = filedialog.askdirectory(
                parent=dlg,
                title="Select Folder to Save Annotations"
            )
            if dir_path:
                save_var.set(dir_path)

        btn_kw = dict(bg="#313244", fg="#cdd6f4", activebackground="#45475a",
                      activeforeground="#cdd6f4", relief=tk.FLAT, padx=10, pady=2,
                      font=("Segoe UI", 9, "bold"))

        btn_browse_vid = tk.Button(content_frame, text="Browse...", command=browse_video, **btn_kw)
        btn_browse_vid.grid(row=0, column=2, padx=4, pady=6)

        btn_browse_save = tk.Button(content_frame, text="Browse...", command=browse_save, **btn_kw)
        btn_browse_save.grid(row=1, column=2, padx=4, pady=6)

        content_frame.columnconfigure(1, weight=1)

        # Footer Buttons
        footer = tk.Frame(dlg, bg="#1e1e2e", padx=20, pady=10)
        footer.pack(fill=tk.X)

        def on_confirm():
            v_path = video_var.get().strip()
            s_dir = save_var.get().strip()

            if not v_path:
                messagebox.showerror("Missing Video", "Please select a video file.", parent=dlg)
                return
            if not Path(v_path).is_file():
                messagebox.showerror("Invalid File", f"The video file does not exist:\n{v_path}", parent=dlg)
                return
            if not s_dir:
                messagebox.showerror("Missing Folder", "Please select a save folder for annotations.", parent=dlg)
                return

            # Test opening video
            test_cap = cv2.VideoCapture(v_path)
            if not test_cap.isOpened():
                test_cap.release()
                messagebox.showerror("Error", f"OpenCV could not open this video file:\n{v_path}", parent=dlg)
                return
            test_cap.release()

            # Ensure save dir exists
            try:
                Path(s_dir).mkdir(parents=True, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Folder Error", f"Could not create save folder:\n{e}", parent=dlg)
                return

            dlg.destroy()
            self._load_project(v_path, s_dir)

        def on_cancel():
            dlg.destroy()

        btn_confirm = tk.Button(
            footer, text="▶ Start Annotation", command=on_confirm,
            bg="#89b4fa", fg="#1e1e2e", activebackground="#b4befe",
            activeforeground="#1e1e2e", relief=tk.FLAT, padx=16, pady=4,
            font=("Segoe UI", 10, "bold")
        )
        btn_confirm.pack(side=tk.RIGHT, padx=5)

        btn_cancel = tk.Button(
            footer, text="Cancel", command=on_cancel,
            bg="#313244", fg="#cdd6f4", activebackground="#45475a",
            activeforeground="#cdd6f4", relief=tk.FLAT, padx=12, pady=4,
            font=("Segoe UI", 10)
        )
        btn_cancel.pack(side=tk.RIGHT, padx=5)

        dlg.wait_window()

    def _change_save_dir_dialog(self):
        """Allows changing only the annotation save folder."""
        from tkinter import filedialog
        new_dir = filedialog.askdirectory(
            title="Select New Folder to Save Annotations",
            initialdir=str(self.dataset.dataset_dir) if self.dataset else None
        )
        if not new_dir:
            return

        # Wait for background queue
        if hasattr(self, 'save_queue') and not self.save_queue.empty():
            self.message_var.set("Saving pending changes in background... please wait.")
            self.root.update_idletasks()
            self.save_queue.join()

        self.dataset = DatasetManager(Path(new_dir))
        self._load_classes_from_yaml()
        self._update_class_listbox()
        self._load_existing_annotations()

        save_name = Path(new_dir).name
        video_name = Path(self.video_path).name if self.video_path else "(None)"
        self.path_info_var.set(f"Video: {video_name}  |  Save: {save_name}")
        self.message_var.set(f"Save directory changed to: {new_dir}")
        self._display_current_frame()

    def _load_project(self, video_path, dataset_dir):
        """Initializes the dataset manager and video capture for the given paths."""
        # Wait for any background queue to clear
        if hasattr(self, 'save_queue') and not self.save_queue.empty():
            self.message_var.set("Saving pending changes in background... please wait.")
            self.root.update_idletasks()
            self.save_queue.join()

        # Stop playback if playing
        if self.state == self.STATE_PLAYING:
            self._on_play_pause()

        # Release current capture
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # Initialize DatasetManager with selected folder
        self.dataset = DatasetManager(Path(dataset_dir))

        # Re-load classes definition from data.yaml if it exists in the selected folder
        self._load_classes_from_yaml()
        self._update_class_listbox()

        # Initialize new video
        self.video_path = str(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Could not open video file: {self.video_path}")
            self.cap = None
            return

        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self.video_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        self.video_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        # Reset states
        self.frame_cache.clear()
        self.annotations.clear()
        self.current_frame_idx = 0
        self.cap_next_idx = 0
        self.active_box = None
        self.state = self.STATE_FROZEN
        self.zoom_factor = 1.0
        self.pan_x = self.video_w / 2.0
        self.pan_y = self.video_h / 2.0

        # Load existing annotations for this specific video
        self._load_existing_annotations()

        # Load first frame's annotation if it exists
        if 0 in self.annotations:
            self.active_box = list(self.annotations[0]["box"])
            self._update_active_class(self.annotations[0].get("class_id", 0))

        # Update path display in UI
        video_name = Path(self.video_path).name
        save_name = Path(dataset_dir).name
        self.path_info_var.set(f"Video: {video_name}  |  Save: {save_name}")
        self.root.title(f"Video Frame Annotator — {video_name}")

        # Display first frame
        self._read_frame(0)
        self._display_current_frame()
        self.message_var.set(f"Loaded: {video_name} ({self.total_frames} frames). First frame frozen.")

    def _split_dataset(self):
        if not self.dataset:
            messagebox.showwarning("Dataset Split", "Please open a video and define a save location first.")
            return
        import random
        import shutil

        # Ensure split directories exist
        subfolders = ["train", "val", "test"]
        for sub in subfolders:
            (self.dataset.images_dir / sub).mkdir(parents=True, exist_ok=True)
            (self.dataset.labels_dir / sub).mkdir(parents=True, exist_ok=True)

        # Wait for background queue to clear
        if not self.save_queue.empty():
            self.save_queue.join()

        # Find all unsplit image-label pairs in raw directories
        unsplit_pairs = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for img_path in self.dataset.images_dir.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in extensions:
                lbl_path = self.dataset.labels_dir / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    unsplit_pairs.append((img_path, lbl_path))

        if not unsplit_pairs:
            messagebox.showinfo("Dataset Split", "No unsplit annotations found in raw directories.")
            return

        # Randomly shuffle and split
        random.shuffle(unsplit_pairs)
        n = len(unsplit_pairs)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)

        splits = {
            "train": unsplit_pairs[:n_train],
            "val": unsplit_pairs[n_train:n_train + n_val],
            "test": unsplit_pairs[n_train + n_val:]
        }

        # Handle small dataset adjustments
        if not splits["test"] and len(unsplit_pairs) >= 3:
            splits["test"] = [unsplit_pairs.pop()]
            if not splits["val"]:
                splits["val"] = [unsplit_pairs.pop()]
            splits["train"] = unsplit_pairs

        # Move files
        counts = {"train": 0, "val": 0, "test": 0}
        for split_name, pairs in splits.items():
            img_dest_dir = self.dataset.images_dir / split_name
            lbl_dest_dir = self.dataset.labels_dir / split_name
            for img_path, lbl_path in pairs:
                try:
                    # Move to destination subfolder
                    shutil.move(str(img_path), str(img_dest_dir / img_path.name))
                    shutil.move(str(lbl_path), str(lbl_dest_dir / lbl_path.name))
                    
                    # Update local annotation path reference if currently loaded
                    # (Find the frame_idx from prefix)
                    parts = lbl_path.stem.split("_")
                    try:
                        frame_idx = int(parts[-1])
                        if frame_idx in self.annotations:
                            self.annotations[frame_idx]["file_path"] = lbl_dest_dir / lbl_path.name
                    except ValueError:
                        pass

                    counts[split_name] += 1
                except Exception as e:
                    print(f"Error moving file in split: {e}")

        # Write data.yaml in root dataset folder
        self._save_classes_to_yaml()

        msg = f"Dataset split completed successfully!\n\nMoved:\n- Train: {counts['train']} pairs\n- Val: {counts['val']} pairs\n- Test: {counts['test']} pairs\n\nCreated/Updated data.yaml"
        messagebox.showinfo("Dataset Split", msg)
        self._display_current_frame()

    def _prompt_completion_split(self):
        # Wait for background queue to clear
        if not self.save_queue.empty():
            self.save_queue.join()

        ans = messagebox.askyesno(
            "Video Completed",
            "You have reached the end of the video.\n\n"
            "Would you like to split the annotated frames into Train, Test, and Validation datasets now?"
        )
        if ans:
            self._split_dataset()

    def _save_worker(self):
        import queue
        while True:
            try:
                task = self.save_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if task is None:
                break

            image_path, frame, label_path, content = task
            try:
                if not image_path.exists():
                    cv2.imwrite(str(image_path), frame)
                label_path.write_text(content, encoding="utf-8")
            except Exception as e:
                print(f"Error saving in background: {e}")
            finally:
                self.save_queue.task_done()

    def _skip_frame(self):
        if self.state == self.STATE_FROZEN:
            self.state = self.STATE_PLAYING
            self.btn_play.config(text="⏸ Pause")
            self.message_var.set("Playing...")
            self._play_tick()
        else:
            self.message_var.set("Skipped.")

    def _load_classes_from_yaml(self):
        if not self.dataset:
            return
        yaml_path = self.dataset.dataset_dir / "data.yaml"
        if yaml_path.exists():
            try:
                import yaml
                data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
                if data and "names" in data:
                    names = data["names"]
                    if isinstance(names, dict):
                        self.classes = {int(k): str(v) for k, v in names.items()}
                    elif isinstance(names, list):
                        self.classes = {i: str(v) for i, v in enumerate(names)}
            except Exception as e:
                print(f"Error loading data.yaml: {e}")

    def _save_classes_to_yaml(self):
        if not self.dataset:
            return
        yaml_path = self.dataset.dataset_dir / "data.yaml"
        names_str = "\n".join(f"  {cid}: {name}" for cid, name in sorted(self.classes.items()))
        yaml_content = f"""path: {str(self.dataset.dataset_dir.resolve())}
train: images/train
val: images/val
test: images/test

names:
{names_str}
"""
        try:
            yaml_path.write_text(yaml_content, encoding="utf-8")
        except Exception as e:
            print(f"Error writing data.yaml: {e}")

    def _on_class_listbox_select(self, event=None):
        selection = self.class_listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        item_str = self.class_listbox.get(idx)
        if ":" in item_str:
            cid_str, name = item_str.split(":", 1)
            cid = int(cid_str.strip())
            name = name.strip()
            
            self.active_class_id = cid
            self.active_class_name = name
            
            self.entry_class_id.delete(0, tk.END)
            self.entry_class_id.insert(0, str(cid))
            self.entry_class_name.delete(0, tk.END)
            self.entry_class_name.insert(0, name)

            if self.active_box is not None:
                self._save_frame_data()
                self._display_current_frame()

    def _update_class_listbox(self):
        self.class_listbox.delete(0, tk.END)
        for cid, name in sorted(self.classes.items()):
            self.class_listbox.insert(tk.END, f"{cid}: {name}")
        
        # Select active class if it exists in the listbox
        for i, item_str in enumerate(self.class_listbox.get(0, tk.END)):
            if item_str.startswith(f"{self.active_class_id}:"):
                self.class_listbox.selection_clear(0, tk.END)
                self.class_listbox.selection_set(i)
                self.class_listbox.see(i)
                break

    def _add_class(self):
        try:
            cid = int(self.entry_class_id.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Class ID must be an integer.")
            return

        name = self.entry_class_name.get().strip()
        if not name:
            messagebox.showerror("Error", "Class Name cannot be empty.")
            return

        if cid in self.classes:
            ans = messagebox.askyesno("Class Exists", f"Class ID {cid} already exists as '{self.classes[cid]}'. Overwrite name?")
            if not ans:
                return

        self.classes[cid] = name
        self.active_class_id = cid
        self.active_class_name = name
        
        self._update_class_listbox()
        self._save_classes_to_yaml()
        
        if self.active_box is not None:
            self._save_frame_data()
            self._display_current_frame()
        self.message_var.set(f"Added class {cid}: {name}")

    def _rename_class(self):
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showerror("Error", "Select a class from the list to rename.")
            return
        
        item_str = self.class_listbox.get(selection[0])
        cid = int(item_str.split(":", 1)[0].strip())
        
        new_name = self.entry_class_name.get().strip()
        if not new_name:
            messagebox.showerror("Error", "Class Name cannot be empty.")
            return
        
        self.classes[cid] = new_name
        if self.active_class_id == cid:
            self.active_class_name = new_name
            
        self._update_class_listbox()
        self._save_classes_to_yaml()
        
        if self.active_box is not None:
            self._save_frame_data()
            self._display_current_frame()
        self.message_var.set(f"Renamed class {cid} to {new_name}")

    def _delete_class(self):
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showerror("Error", "Select a class from the list to delete.")
            return
        
        item_str = self.class_listbox.get(selection[0])
        cid = int(item_str.split(":", 1)[0].strip())
        name = self.classes[cid]
        
        if len(self.classes) <= 1:
            messagebox.showerror("Error", "Cannot delete the last remaining class.")
            return
            
        ans = messagebox.askyesno("Delete Class", f"Are you sure you want to delete class {cid}: {name}?")
        if not ans:
            return
            
        del self.classes[cid]
        
        if self.active_class_id == cid:
            first_cid = sorted(self.classes.keys())[0]
            self.active_class_id = first_cid
            self.active_class_name = self.classes[first_cid]
            
        self._update_class_listbox()
        self._save_classes_to_yaml()
        
        if self.active_box is not None:
            self._save_frame_data()
            self._display_current_frame()
        self.message_var.set(f"Deleted class {cid}: {name}")

    def _update_active_class(self, class_id):
        self.active_class_id = class_id
        self.active_class_name = self.classes.get(class_id, f"Class {class_id}")
        if class_id not in self.classes:
            self.classes[class_id] = f"Class {class_id}"
            self._update_class_listbox()
            self._save_classes_to_yaml()
        else:
            for i, item_str in enumerate(self.class_listbox.get(0, tk.END)):
                if item_str.startswith(f"{class_id}:"):
                    self.class_listbox.selection_clear(0, tk.END)
                    self.class_listbox.selection_set(i)
                    self.class_listbox.see(i)
                    break

    def _on_num_key(self, num):
        if num in self.classes:
            self._update_active_class(num)
            if self.active_box is not None:
                self._save_frame_data()
                self._display_current_frame()
            self.message_var.set(f"Switched to class {num}: {self.classes[num]}")

    # ===================================================================
    # Cleanup
    # ===================================================================
    def _on_close(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
        if self.cap is not None:
            self.cap.release()
        # Shut down saving thread
        self.save_queue.put(None)
        self.root.destroy()


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1100x750")
    root.minsize(800, 600)
    app = AnnotatorApp(root)
    root.mainloop()
