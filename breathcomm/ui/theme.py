"""Colour themes and the Qt stylesheet."""

THEMES = {
    "dark": {
        "bg": "#0e1116", "panel": "#151a21", "card": "#161b22", "card_active": "#1b222c",
        "border": "#2a323d", "accent": "#4fa3ff", "text": "#e8ecf1", "text_dim": "#7d8794",
        "target": (160, 166, 176, 190),     # gray template
        "live": (57, 226, 125, 255),        # green spirometer
        "cursor": (255, 196, 70, 170),
        "grid": (255, 255, 255, 22),
        "button": "#232b36", "button_hover": "#2d3744", "danger": "#e0555b",
    },
    "light": {
        "bg": "#f4f5f7", "panel": "#ffffff", "card": "#ffffff", "card_active": "#ffffff",
        "border": "#d3d8df", "accent": "#1f6fd1", "text": "#15191f", "text_dim": "#6b7480",
        "target": (120, 124, 132, 170),
        "live": (0, 170, 70, 255),
        "cursor": (200, 120, 0, 170),
        "grid": (0, 0, 0, 22),
        "button": "#e8ebef", "button_hover": "#dde1e7", "danger": "#c93c42",
    },
}


def stylesheet(th):
    return f"""
    QWidget {{ background: {th['bg']}; color: {th['text']}; font-size: 14px; }}
    QTabWidget::pane {{ border: none; }}
    QTabBar {{ font-size: 15px; font-weight: 600; }}
    QTabBar::tab {{ background: transparent; color: {th['text_dim']}; padding: 12px 26px; border: none;
                    border-bottom: 3px solid transparent; }}
    QTabBar::tab:selected {{ color: {th['text']}; border-bottom: 3px solid {th['accent']}; }}
    QTabBar::tab:hover {{ color: {th['text']}; }}
    QPushButton {{ background: {th['button']}; border: 1px solid {th['border']}; border-radius: 8px;
                   padding: 9px 18px; font-weight: 600; letter-spacing: 0.5px; }}
    QPushButton:hover {{ background: {th['button_hover']}; }}
    QPushButton:disabled {{ color: {th['text_dim']}; }}
    QPushButton[primary="true"] {{ background: {th['accent']}; color: white; border: none; }}
    QPushButton[danger="true"] {{ color: {th['danger']}; }}
    QGroupBox {{ border: 1px solid {th['border']}; border-radius: 10px; margin-top: 14px;
                 padding: 12px 10px 10px 10px; background: {th['panel']}; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {th['text_dim']};
                        font-weight: 600; letter-spacing: 1px; }}
    QGroupBox QWidget {{ background: {th['panel']}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {th['bg']}; border: 1px solid {th['border']};
                 border-radius: 6px; padding: 5px 8px; }}
    QTableWidget {{ background: {th['panel']}; gridline-color: {th['border']}; border: none; }}
    QHeaderView::section {{ background: {th['panel']}; color: {th['text_dim']}; border: none;
                            border-bottom: 1px solid {th['border']}; padding: 4px; }}
    QProgressBar {{ border: 1px solid {th['border']}; border-radius: 6px; text-align: center; height: 18px; }}
    QProgressBar::chunk {{ background: {th['accent']}; border-radius: 5px; }}
    QStatusBar {{ background: {th['panel']}; border-top: 1px solid {th['border']}; }}
    QStatusBar QLabel {{ background: transparent; color: {th['text_dim']}; padding: 0 12px; }}
    QLabel[role="info_big"] {{ font-size: 22px; font-weight: 600; }}
    QLabel[role="info_key"] {{ color: {th['text_dim']}; font-size: 12px; letter-spacing: 1px; }}
    QLabel[role="instruction"] {{ font-size: 26px; font-weight: 600; }}
    QCheckBox {{ spacing: 8px; }}
    """
