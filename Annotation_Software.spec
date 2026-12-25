# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Annotation Software
Generates a standalone Windows executable (.exe) for the Video Frame Annotator.

Usage:
    pip install pyinstaller
    pyinstaller Annotation_Software.spec
"""

import sys
from pathlib import Path

block_cipher = None

# Analysis configuration
a = Analysis(
    ['app.py'],
    pathex=['.'],
    binaries=[],
    datas=[],
    hiddenimports=[
        'PIL',
        'PIL.Image',
        'PIL.ImageTk',
        'PIL._tkinter_finder',
        'cv2',
        'numpy',
        'yaml',
        'tkinter',
        'tkinter.filedialog',
        'tkinter.messagebox',
        'tkinter.ttk',
        'config',
        'dataset_manager',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude heavy ML/scientific packages not used by the manual annotator GUI
        # (This keeps the .exe build small and fast instead of multi-gigabytes)
        'torch',
        'torchvision',
        'ultralytics',
        'matplotlib',
        'polars',
        'scipy',
        'IPython',
        'jupyter',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# Standalone single-file executable (Onefile mode)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Annotation Software',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Set to True if you want a debug console window behind the GUI
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # Set to 'your_icon.ico' if you add an icon file
)
