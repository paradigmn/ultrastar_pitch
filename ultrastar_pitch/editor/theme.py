#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cohesive dark studio Qt theme (Fusion + refined QSS) for the ultrastar_pitch Song Editor mockup.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


# Shared color tokens (used by both QSS and custom QPainter widgets)
COLORS = {
    "bg_base": "#14171d",
    "bg_panel": "#1a1e26",
    "bg_surface": "#222733",
    "bg_elevated": "#2a303f",
    "bg_hover": "#31384a",
    "border": "#2f3646",
    "border_strong": "#3f495e",
    "text_primary": "#e6ebf5",
    "text_secondary": "#9aa6bd",
    "text_muted": "#6c778d",
    "accent": "#4c8dff",
    "accent_hover": "#659eff",
    "accent_soft": "#243757",
    # Note kinds
    "note_normal": "#3b78d8",
    "note_normal_border": "#6ca2f7",
    "note_golden": "#d9971e",
    "note_golden_border": "#ffd066",
    "note_freestyle": "#6a6494",
    "note_freestyle_border": "#a29bd1",
    "note_rap": "#c45b6f",
    "note_rap_border": "#f08fa2",
    "note_golden_rap": "#cc7d2b",
    "note_golden_rap_border": "#ffb966",
    "note_selected": "#ffffff",
    # Overlays & semantics
    "rmvpe": "#2dd4bf",        # glowing teal for RMVPE continuous F0
    "waveform_mix": "#475569",
    "waveform_vocals": "#38bdf8",
    "onset": "#a78bfa",
    "ghost": "#94a3b8",
    "playhead": "#f43f5e",
    "error": "#ef4444",
    "warning": "#f59e0b",
    "success": "#22c55e",
    "anchor": "#38bdf8",
}


QSS = f"""
QMainWindow, QDialog {{
    background-color: {COLORS["bg_base"]};
    color: {COLORS["text_primary"]};
}}

QWidget {{
    color: {COLORS["text_primary"]};
    font-family: "Inter", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 12px;
}}

QMenuBar {{
    background-color: {COLORS["bg_base"]};
    border-bottom: 1px solid {COLORS["border"]};
    padding: 2px 6px;
}}
QMenuBar::item {{
    padding: 4px 9px;
    border-radius: 4px;
}}
QMenuBar::item:selected {{
    background-color: {COLORS["bg_elevated"]};
}}
QMenu {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border_strong"]};
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {COLORS["accent_soft"]};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {COLORS["border"]};
    margin: 4px 8px;
}}

QToolBar {{
    background-color: {COLORS["bg_panel"]};
    border-bottom: 1px solid {COLORS["border"]};
    spacing: 6px;
    padding: 5px 8px;
}}
QToolBar::separator {{
    width: 1px;
    background-color: {COLORS["border"]};
    margin: 4px 6px;
}}

QPushButton, QToolButton {{
    background-color: {COLORS["bg_surface"]};
    color: {COLORS["text_primary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    padding: 5px 10px;
    font-weight: 500;
}}
QPushButton:hover, QToolButton:hover {{
    background-color: {COLORS["bg_hover"]};
    border-color: {COLORS["border_strong"]};
}}
QPushButton:pressed, QToolButton:pressed {{
    background-color: {COLORS["bg_elevated"]};
}}
QPushButton:checked, QToolButton:checked {{
    background-color: {COLORS["accent_soft"]};
    border-color: {COLORS["accent"]};
    color: #ffffff;
}}
QPushButton:disabled, QToolButton:disabled {{
    color: {COLORS["text_muted"]};
    background-color: {COLORS["bg_base"]};
    border-color: {COLORS["border"]};
}}

QPushButton[role="primary"] {{
    background-color: {COLORS["accent"]};
    border-color: {COLORS["accent"]};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton[role="primary"]:hover {{
    background-color: {COLORS["accent_hover"]};
}}

QPushButton[role="pill"] {{
    border-radius: 11px;
    padding: 3px 9px;
    font-size: 11px;
}}

QPushButton[role="alert-pill"] {{
    background-color: #7f1d1d;
    border: 1px solid #ef4444;
    border-radius: 11px;
    color: #fef2f2;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton[role="alert-pill"]:hover {{
    background-color: #991b1b;
    border-color: #f87171;
}}
QPushButton[role="alert-pill"]:pressed {{
    background-color: #6b1616;
}}

QPushButton[role="chip"] {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 12px;
}}
QPushButton[role="chip"][selected="true"] {{
    background-color: {COLORS["accent_soft"]};
    border: 1px solid {COLORS["accent"]};
    color: #ffffff;
    font-weight: 600;
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background-color: {COLORS["bg_base"]};
    color: {COLORS["text_primary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 4px;
    padding: 4px 7px;
    selection-background-color: {COLORS["accent"]};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border-color: {COLORS["accent"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QTabWidget::pane {{
    border: 1px solid {COLORS["border"]};
    border-top: none;
    background-color: {COLORS["bg_panel"]};
}}
QTabBar::tab {{
    background-color: {COLORS["bg_base"]};
    color: {COLORS["text_secondary"]};
    border: 1px solid {COLORS["border"]};
    border-bottom: none;
    padding: 6px 8px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-weight: 500;
}}
QTabBar::tab:selected {{
    background-color: {COLORS["bg_panel"]};
    color: {COLORS["text_primary"]};
    border-bottom: 2px solid {COLORS["accent"]};
}}
QTabBar::tab:hover:!selected {{
    background-color: {COLORS["bg_surface"]};
}}

QListWidget, QTableWidget, QTreeWidget {{
    background-color: {COLORS["bg_panel"]};
    border: none;
    outline: none;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-bottom: 1px solid {COLORS["bg_surface"]};
}}
QListWidget::item:selected {{
    background-color: {COLORS["accent_soft"]};
    color: #ffffff;
}}
QListWidget::item:hover:!selected {{
    background-color: {COLORS["bg_surface"]};
}}

QSplitter::handle {{
    background-color: {COLORS["border"]};
}}
QSplitter::handle:horizontal {{
    width: 2px;
}}
QSplitter::handle:vertical {{
    height: 2px;
}}
QSplitter::handle:hover {{
    background-color: {COLORS["accent"]};
}}

QGroupBox {{
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: {COLORS["text_secondary"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {COLORS["bg_elevated"]};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {COLORS["accent"]};
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}}
QSlider::sub-page:horizontal {{
    background: {COLORS["accent"]};
    border-radius: 2px;
}}

QProgressBar {{
    background-color: {COLORS["bg_surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 4px;
    text-align: center;
    height: 16px;
    font-size: 11px;
}}
QProgressBar::chunk {{
    background-color: {COLORS["accent"]};
    border-radius: 3px;
}}

QScrollBar:vertical {{
    background: {COLORS["bg_base"]};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {COLORS["bg_elevated"]};
    min-height: 28px;
    border-radius: 4px;
    margin: 2px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLORS["border_strong"]};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: {COLORS["bg_base"]};
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {COLORS["bg_elevated"]};
    min-width: 28px;
    border-radius: 4px;
    margin: 2px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {COLORS["border_strong"]};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QLabel[role="section"] {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
    color: {COLORS["text_secondary"]};
    text-transform: uppercase;
}}
QLabel[role="muted"] {{
    color: {COLORS["text_secondary"]};
    font-size: 11px;
}}
QLabel[role="badge-error"] {{
    background-color: #3f1d24;
    color: #fca5a5;
    border: 1px solid #7f1d1d;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[role="badge-warn"] {{
    background-color: #3d2c12;
    color: #fcd34d;
    border: 1px solid #854d0e;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[role="badge-ok"] {{
    background-color: #143322;
    color: #86efac;
    border: 1px solid #166534;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[role="badge-info"] {{
    background-color: #172d47;
    color: #7dd3fc;
    border: 1px solid #0369a1;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}

QFrame[role="panel"] {{
    background-color: {COLORS["bg_panel"]};
    border: 1px solid {COLORS["border"]};
}}
QFrame[role="transport"] {{
    background-color: {COLORS["bg_panel"]};
    border-top: 1px solid {COLORS["border"]};
}}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Apply Qt Fusion style, dark QPalette, and custom QSS."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_base"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_base"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["bg_surface"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(COLORS["bg_surface"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_surface"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
