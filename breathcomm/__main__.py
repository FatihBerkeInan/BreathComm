"""Entry point:  python -m breathcomm [--participant P001] [--source serial --port COM5 ...]"""
import argparse
import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from .config import AppConfig


def main(argv=None):
    ap = argparse.ArgumentParser(description="Respiratory-pattern communication experiment")
    ap.add_argument("--participant", default="P001")
    ap.add_argument("--source", choices=["sim", "serial"], default="sim")
    ap.add_argument("--sim-mode", choices=["follow", "spontaneous", "keyboard"], default="follow")
    ap.add_argument("--port", default="")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--signal", choices=["volume", "flow"], default="volume",
                    help="what the spirometer channel carries")
    ap.add_argument("--columns", default="timestamp,spiro,ecg,emg")
    ap.add_argument("--time-scale", type=float, default=1.0, help="device timestamp units -> s (0.001 for ms)")
    ap.add_argument("--host-time", action="store_true", help="ignore device timestamps")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--windowed", action="store_true", help="don't start maximised")
    args = ap.parse_args(argv)

    cfg = AppConfig(participant_id=args.participant)
    if args.data_root:
        cfg.data_root = args.data_root
    cfg.display.theme = args.theme
    a = cfg.acq
    a.source, a.sim_mode, a.port, a.baud = args.source, args.sim_mode, args.port, args.baud
    a.spiro_signal, a.columns, a.time_scale, a.use_host_time = args.signal, args.columns, args.time_scale, args.host_time

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("BreathComm")

    from .app_state import AppState
    from .ui.main_window import MainWindow
    st = AppState(cfg)
    win = MainWindow(st)
    try:
        st.connect_source()
    except Exception as e:  # e.g. serial port busy: app still opens, reconnect from DATA tab
        st.source = None
        print(f"Could not start data source: {e}", file=sys.stderr)
    win.resize(1500, 950)
    if args.windowed:
        win.show()
    else:
        win.showMaximized()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
