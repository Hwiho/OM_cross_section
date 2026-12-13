# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for corporate Windows offline deployment (N15)."""

from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "calibration_presets.json"), "."),
        (str(ROOT / "web" / "templates" / "index.html"), "web/templates"),
    ],
    hiddenimports=[
        "sklearn.ensemble._hist_gradient_boosting",
        "tifffile",
        "openpyxl",
        "flask",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "tensorflow",
        "onnxruntime",
        "pytest",
        "IPython",
        "notebook",
        "jupyter",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OM_CrossSection_Analyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OM_CrossSection_Analyzer",
)
