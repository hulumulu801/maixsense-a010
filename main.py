#!/usr/bin/env python3
import argparse
import queue
import time
import tkinter as tk
from pathlib import Path
import numpy as np
from PIL import ImageTk
from camera import Camera
from protocol import decode_mm
from processing import filter_depth, detect_regions
from visualization import render


def parse_args():
    p = argparse.ArgumentParser(description='MaixSense A010 — три окна ToF')
    p.add_argument('--port', default='/dev/ttyUSB0')
    p.add_argument('--baudrate', type=int, default=115200)
    p.add_argument('--fps', type=int, choices=range(1,20), default=10)
    p.add_argument('--unit', type=int, choices=range(10), default=0)
    p.add_argument('--binning', type=int, choices=[1,2,4], default=1)
    p.add_argument('--disp', type=int, choices=[2,3,4,5,6,7], default=3)
    p.add_argument('--keepalive', action='store_true', help='AT+ISP? каждые 100 мс')
    p.add_argument('--init-usb', action='store_true', help='Автоматически включить USB-поток через AT+DISP=2')
    p.add_argument('--no-config', action='store_true', help='Не изменять настройки сенсора; UNIT должен совпадать с текущим режимом')
    p.add_argument('--min-mm', type=float, default=100)
    p.add_argument('--max-mm', type=float, default=2000)
    p.add_argument('--edge-mm', type=float, default=80)
    p.add_argument('--min-area', type=int, default=20, help='Минимум пикселей при 100x100, масштабируется для binning')
    p.add_argument('--objects', type=int, default=5)
    p.add_argument('--keep-255', action='store_true', help='Считать код 255 измерением, а не насыщением')
    p.add_argument('--flip-x', action='store_true')
    p.add_argument('--flip-y', action='store_true')
    p.add_argument('--demo', action='store_true')
    p.add_argument('--frames', type=int, default=0, help='Автоматически завершить после N отображённых кадров (0 — без ограничения)')
    p.add_argument('--output', type=Path, default=Path('snapshots'))
    a = p.parse_args()
    if a.init_usb and not a.keepalive:
        p.error('--init-usb требует --keepalive')

    if a.init_usb and a.no_config:
        p.error('--init-usb несовместим с --no-config')

    if a.keepalive and not (a.no_config or a.init_usb):
        p.error('--keepalive требует --no-config или --init-usb')
    if not (np.isfinite([a.min_mm,a.max_mm,a.edge_mm]).all() and 0 <= a.min_mm < a.max_mm and a.edge_mm>0 and a.min_area>0 and 1<=a.objects<=20 and a.frames>=0 and a.baudrate>0):
        p.error('Некорректные диапазоны параметров')
    return a


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.camera = Camera(args)
        self.images, self.labels, self.status = [], [], []
        self.last = None
        self.last_time = 0
        self.displayed = 0
        self.fps = 0.
        self.closing = False
        self.windows = [root, tk.Toplevel(root), tk.Toplevel(root)]
        titles = ['01 | Карта глубины', '02 | Ближайшие области', '03 | Исходное ToF-изображение']
        positions = [(0,40),(490,40),(985,40)] if root.winfo_screenwidth()>=1420 else [(0,40),(490,40),(180,300)]
        for win,title,(x,y) in zip(self.windows,titles,positions):
            win.title('A010 — '+title)
            win.configure(bg='#10151d')
            win.geometry(f'+{x}+{y}')
            win.protocol('WM_DELETE_WINDOW',self.close)
            win.bind('<Escape>',lambda e:self.close())
            win.bind('<Key-q>',lambda e:self.close())
            win.bind('<Key-s>',lambda e:self.snapshot())
            label=tk.Label(win,bg='#10151d',width=52,height=22,text='Ожидание кадра...',fg='white')
            label.pack(padx=8,pady=8)
            status=tk.Label(win,bg='#10151d',fg='white',justify='left',anchor='w',wraplength=460,font=('Sans',10))
            status.pack(fill='x',padx=8,pady=(0,8))
            self.labels.append(label)
            self.status.append(status)
        self.camera.start()
        self.root.after(20,self.tick)

    def tick(self):
        if self.closing:
            return
        if self.camera.error:
            for s in self.status: s.config(text='Ошибка: '+self.camera.error)
            for label in self.labels: label.config(image='',text='Нет актуальных данных',width=52,height=22)
            self.last=None
            self.root.after(200,self.tick)
            return
        try:
            received, frame = self.camera.frames.get_nowait()
        except queue.Empty:
            if time.monotonic()-self.last_time>2:
                for s in self.status: s.config(text=f'{self.camera.status}\nНет свежих кадров / {self.camera.unit_status}')
                if self.last is not None:
                    for label in self.labels: label.config(image='',text='Нет актуальных данных',width=52,height=22)
                    self.last=None
            self.root.after(20,self.tick)
            return
        a=self.args
        raw=frame.raw
        if a.flip_x: raw=raw[:,::-1]
        if a.flip_y: raw=raw[::-1,:]
        depth=filter_depth(decode_mm(raw,a.unit,not a.keep_255))
        area=max(3,round(a.min_area*raw.size/10000))
        regions=detect_regions(depth,a.min_mm,a.max_mm,a.edge_mm,area,a.objects)
        images=render(depth,raw,regions,a.min_mm,a.max_mm)
        self.images=[ImageTk.PhotoImage(img) for img in images]
        for label,photo in zip(self.labels,self.images):
            label.config(image=photo,width=photo.width(),height=photo.height(),text='')
        now=time.monotonic()
        if self.displayed and now-self.last_time<2:
            rate=1/max(.001,now-self.last_time)
            self.fps=rate if self.fps==0 else .85*self.fps+.15*rate
        self.last_time=now
        self.displayed+=1
        common=f'Кадр {frame.id} | {raw.shape[1]}×{raw.shape[0]} | GUI {self.fps:.1f} FPS\n{self.camera.unit_status} | RX: {self.camera.received} | ошибок пакетов: {self.camera.parser.bad}'
        valid=np.isfinite(depth)
        self.status[0].config(text=common+f'\nВалидные точки: {valid.mean()*100:.0f}% | шкала {a.min_mm:g}–{a.max_mm:g} мм\nКрасный — ближе, синий — дальше; тёмный — нет данных')
        lines=[f'#{i}: ближайшая {r.near:.0f} мм | медиана {r.median:.0f} мм | {r.area} px' for i,r in enumerate(regions,1)]
        self.status[1].config(text=common+'\n'+('\n'.join(lines) if lines else 'Нет областей в заданном диапазоне')+'\nРасстояние: 10-й процентиль области, не одиночный пиксель')
        self.status[2].config(text=common+'\nИсходные 8-битные коды ToF (не RGB и не IR-интенсивность)\nS — сохранить кадр; Q / Esc — выход')
        self.last=(frame.id, raw.copy(),depth,images)
        if a.frames and self.displayed>=a.frames:
            print(f'Показано кадров: {self.displayed}',flush=True)
            self.close()
        else:
            self.root.after(10,self.tick)

    def snapshot(self):
        if self.last is None: return
        fid,raw,depth,images=self.last
        path=self.args.output / f'{time.time_ns()}_{fid}'
        try:
            path.mkdir(parents=True)
            for name,img in zip(('depth','objects','raw'),images): img.save(path/(name+'.png'))
            np.savez_compressed(path/'frame.npz', raw=raw, depth_mm=depth, unit=self.args.unit, frame_id=fid, unit_status=self.camera.unit_status, demo=self.args.demo)
            print(f'Сохранено: {path}',flush=True)
        except OSError as exc:
            print(f'Ошибка сохранения: {exc}',flush=True)

    def close(self):
        if self.closing:return
        self.closing=True
        self.camera.stop_event.set()
        self.root.destroy()


def main():
    args=parse_args()
    root=tk.Tk()
    app=App(root,args)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()
    finally:
        app.camera.stop_event.set()
        app.camera.join(timeout=3)

if __name__=='__main__': main()
