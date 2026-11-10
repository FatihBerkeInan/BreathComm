from serial.tools import list_ports
from word_rounds.__main__ import main
import sys
ports = list(list_ports.comports())
# Connect automatically only when there is exactly one serial port.
args = ['--source', 'serial', '--baud', '500000', '--sample-rate', '1200',
        '--device-protocol', 'breathcomm_r4', '--columns', 'timestamp,spiro,emg,resp_belt',
        '--time-scale', '0.001', '--signal', 'sensor']
if len(ports) == 1:
    args += ['--port', ports[0].device, '--connect']
sys.argv = [sys.argv[0], *args]
sys.exit(main())
