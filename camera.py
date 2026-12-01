"""Single serial reader, latest-frame mailbox, optional synthetic source."""
import queue
import re
import threading
import time
import numpy as np
from protocol import Frame, FrameParser

class Camera(threading.Thread):
    def __init__(self, args):
        super().__init__(daemon=True)
        self.args = args
        self.stop_event = threading.Event()
        self.frames = queue.Queue(maxsize=1)
        self.error = None
        self.status = 'Подключение...'
        self.unit_status = 'UNIT не подтверждён'
        self.parser = FrameParser()
        self.received = 0

    def publish(self, frame):
        self.received += 1
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait((time.monotonic(), frame))

    def run(self):
        try:
            if self.args.demo:
                self.demo()
            else:
                self.hardware()
        except Exception as exc:
            self.error = str(exc)

    def hardware(self):
        if self.args.keepalive:
            return self.hardware_keepalive()
        import serial
        a = self.args
        with serial.Serial(a.port, a.baudrate, timeout=0.1, write_timeout=1) as uart:
            def cmd(s):
                uart.write((s+'\r').encode('ascii'))
                uart.flush()
                if self.stop_event.wait(.15):
                    raise RuntimeError('Остановлено')
            if not a.no_config:
                cmd('AT+DISP=0')
                cmd('AT+ISP=0')
                uart.reset_input_buffer()
                cmd(f'AT+UNIT={a.unit}')
                cmd(f'AT+BINN={a.binning}')
                cmd(f'AT+FPS={a.fps}')
                uart.reset_input_buffer()
                cmd('AT+UNIT?')
                response = bytearray()
                deadline = time.monotonic() + .35
                while time.monotonic() < deadline and len(response) < 4096:
                    response.extend(uart.read(min(4096-len(response), max(1, uart.in_waiting))))
                # Query response varies by firmware. Accept an explicit UNIT field
                # or a bare numeric line, never an arbitrary digit in the response.
                text = response.decode('ascii', errors='replace')
                matches = re.findall(r'(?im)^\s*(?:\+?UNIT\s*[:=]\s*)?(\d{1,2})\s*$', text)
                if matches:
                    actual = int(matches[-1])
                    if actual != a.unit:
                        raise RuntimeError(f'UNIT={actual}, запрошен {a.unit}; измерения остановлены')
                    self.unit_status = f'UNIT={actual} подтверждён'
                else:
                    self.unit_status = f'UNIT={a.unit} не подтверждён; мм предварительные'
                    print(f'[WARN] AT+UNIT? -> {text!r}; проверьте режим квантования.', flush=True)
                cmd('AT+ISP=1')
                cmd(f'AT+DISP={a.disp}')
            else:
                self.unit_status = f'UNIT={a.unit} задан вручную'
            self.status = f'{a.port} / {a.baudrate}'
            previous_id = None
            while not self.stop_event.is_set():
                chunk = uart.read(min(16384, max(1, uart.in_waiting)))
                for frame in self.parser.feed(chunk):
                    if frame.id != previous_id:
                        previous_id = frame.id
                        self.publish(frame)

    def hardware_keepalive(self):
        reconnects = 0

        while not self.stop_event.is_set():
            self.parser.buffer.clear()

            try:
                self.hardware_session()
                return

            except OSError as exc:
                if self.stop_event.is_set():
                    return

                reconnects += 1

                self.status = (
                    f'Переподключение #{reconnects}: {exc}'
                )

                print(
                    f'[RECONNECT #{reconnects}] {exc}',
                    flush=True
                )

                if self.stop_event.wait(3):
                    return

    def hardware_session(self):
        import serial
        a = self.args

        uart = serial.Serial(
            port=None,
            baudrate=a.baudrate,
            timeout=0.001,
            write_timeout=0.5,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False
        )

        uart.port = a.port
        uart.rts = False
        uart.dtr = False

        tx_stop = threading.Event()
        stream_active = threading.Event()
        tx_errors = []

        def send(cmd):
            if uart.write(cmd) != len(cmd):
                raise IOError("Incomplete serial write")

        def keepalive():
            try:
                if a.init_usb:
                    self.status = "Инициализация USB-потока..."
                    print("[INIT] Enabling USB output", flush=True)

                    for i in range(80):
                        if tx_stop.is_set():
                            return

                        if stream_active.is_set():
                            break

                        cmd = (
                            b"AT+DISP=2\r" if i % 2 == 0
                            else b"AT+DISP?\r"
                        )

                        send(cmd)

                        if tx_stop.wait(0.1):
                            return

                    print("[INIT] Keepalive started", flush=True)

                elif tx_stop.wait(5):
                    return

                i = 0

                while not tx_stop.is_set():
                    cmd = (
                        b"AT+DISP?\r"
                        if a.init_usb and i % 10 == 0
                        else b"AT+ISP?\r"
                    )

                    send(cmd)
                    i += 1

                    if tx_stop.wait(0.1):
                        break

            except Exception as exc:
                tx_errors.append(exc)

        self.unit_status = (
            f'UNIT={a.unit} задан вручную; мм предварительные'
        )

        self.status = (
            f'{a.port} / {a.baudrate} / Keepalive'
        )

        with uart:
            opened_at = time.monotonic()
            last_frame = opened_at
            worker = threading.Thread(
                target=keepalive,
                daemon=True
            )
            worker.start()

            try:
                while not self.stop_event.is_set():
                    if tx_errors:
                        raise OSError(
                            f'Keepalive: {tx_errors[0]}'
                        )

                    chunk = uart.read(
                        max(1, uart.in_waiting)
                    )

                    for frame in self.parser.feed(chunk):
                        last_frame = time.monotonic()

                        if not stream_active.is_set():
                            stream_active.set()
                            self.status = (
                                f'{a.port} / {a.baudrate} / Keepalive'
                            )
                            print("[RX] First valid frame", flush=True)

                        self.publish(frame)

                    now = time.monotonic()

                    if not stream_active.is_set():
                        if now - opened_at > 35:
                            raise TimeoutError(
                                "Watchdog: initialization timeout"
                            )

                    elif now - last_frame > 8:
                        raise TimeoutError(
                            "Watchdog: no valid frames for 8 seconds"
                        )

            finally:
                tx_stop.set()
                worker.join(timeout=1.5)

    def demo(self):
        self.status = 'DEMO — синтетические данные'
        self.unit_status = f'UNIT={self.args.unit} (demo)'
        n = 100//self.args.binning
        y, x = np.indices((n,n)) / n
        rng = np.random.default_rng(42)
        i = 0
        while not self.stop_event.is_set():
            depth = np.full((n,n), 1700.)
            center = .33 + .07*np.sin(i/15)
            depth[(abs(x-center)<.13)&(abs(y-.40)<.15)] = 450
            depth[(x>.60)&(x<.83)&(y>.52)&(y<.83)] = 780
            depth += rng.normal(0, 5, depth.shape)
            p = 5.1*np.sqrt(depth) if self.args.unit == 0 else depth/self.args.unit
            raw = np.clip(np.rint(p), 0, 255).astype(np.uint8)
            raw[rng.random(raw.shape)<.01] = 0
            self.publish(Frame(i % 65536, raw))
            i += 1
            self.stop_event.wait(1/self.args.fps)
