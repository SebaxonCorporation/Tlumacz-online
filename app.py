"""Okno programu."""
import os
import queue
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import models
import pipeline

QUALITY = {"Bardzo słaby PC (tiny)": "tiny", "Słaby PC (base)": "base",
           "Zalecane (small)": "small", "Najdokładniej, wolno (medium)": "medium"}
AUTO = "Wykryj automatycznie"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tłumacz Filmów AI")
        self.geometry("680x560")
        self.minsize(600, 500)
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.names = {v[0]: k for k, v in pipeline.LANGS.items()}

        box = ttk.Frame(self, padding=14)
        box.pack(fill="both", expand=True)
        box.columnconfigure(1, weight=1)

        def row(n, label, widget, sticky="ew"):
            ttk.Label(box, text=label).grid(row=n, column=0, sticky="w", pady=4, padx=(0, 10))
            widget.grid(row=n, column=1, sticky=sticky, pady=4)

        self.video = tk.StringVar()
        file_row = ttk.Frame(box)
        ttk.Entry(file_row, textvariable=self.video).pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Wybierz...", command=self.pick).pack(side="left", padx=(6, 0))
        row(0, "Film:", file_row)

        self.source = tk.StringVar(value=AUTO)
        row(1, "Z języka:", ttk.Combobox(box, textvariable=self.source, state="readonly",
                                         values=[AUTO] + list(self.names)))
        self.target = tk.StringVar(value="Polski")
        targets = [n for n, c in self.names.items() if c not in pipeline.SOURCE_ONLY]
        row(2, "Na język:", ttk.Combobox(box, textvariable=self.target, state="readonly",
                                         values=targets))
        self.quality = tk.StringVar(value="Zalecane (small)")
        row(3, "Jakość:", ttk.Combobox(box, textvariable=self.quality, state="readonly",
                                       values=list(QUALITY)))
        self.speakers = tk.StringVar(value="Auto")
        row(4, "Ile osób mówi:", ttk.Combobox(box, textvariable=self.speakers, state="readonly",
                                              values=["Auto"] + [str(i) for i in range(1, 11)]))
        self.volume = tk.DoubleVar(value=10)
        row(5, "Oryginał pod lektorem (%):",
            tk.Scale(box, from_=0, to=50, orient="horizontal", variable=self.volume))

        buttons = ttk.Frame(box)
        buttons.grid(row=6, column=0, columnspan=2, sticky="ew", pady=8)
        self.download_button = ttk.Button(buttons, text="Pobierz modele", command=self.download)
        self.download_button.pack(side="left")
        self.start_button = ttk.Button(buttons, text="TŁUMACZ FILM", command=self.start)
        self.start_button.pack(side="left", padx=8)
        self.stop_button = ttk.Button(buttons, text="Przerwij", command=self.stop,
                                      state="disabled")
        self.stop_button.pack(side="left")

        self.bar = ttk.Progressbar(box, maximum=1.0)
        self.bar.grid(row=7, column=0, columnspan=2, sticky="ew")
        self.text = tk.Text(box, height=10, state="disabled", wrap="word")
        self.text.grid(row=8, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        box.rowconfigure(8, weight=1)
        self.after(100, self.poll)

    def pick(self):
        path = filedialog.askopenfilename(
            filetypes=[("Filmy", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"), ("Wszystkie", "*.*")])
        if path:
            self.video.set(path)

    def log(self, message):
        self.events.put(("log", message))

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == "log":
                self.text.config(state="normal")
                self.text.insert("end", value + "\n")
                self.text.see("end")
                self.text.config(state="disabled")
            elif kind == "progress":
                self.bar.config(value=value)
            elif kind == "done":
                self.busy(False)
                if value:
                    messagebox.showinfo("Gotowe", f"Zapisano:\n{value}")
                    if hasattr(os, "startfile"):
                        os.startfile(os.path.dirname(os.path.abspath(value)))
            elif kind == "error":
                self.busy(False)
                messagebox.showerror("Błąd", value)
        self.after(100, self.poll)

    def busy(self, state):
        self.start_button.config(state="disabled" if state else "normal")
        self.download_button.config(state="disabled" if state else "normal")
        self.stop_button.config(state="normal" if state else "disabled")
        if not state:
            self.bar.stop()
            self.bar.config(mode="determinate")

    def run(self, job):
        self.cancel.clear()
        self.busy(True)

        def work():
            try:
                self.events.put(("done", job()))
            except pipeline.Cancelled:
                self.log("Przerwano.")
                self.events.put(("done", None))
            except Exception as error:
                self.log(traceback.format_exc())
                self.events.put(("error", str(error)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def download(self):
        size = QUALITY[self.quality.get()]
        target = self.names[self.target.get()]
        self.bar.config(mode="indeterminate")
        self.bar.start()
        self.run(lambda: models.download_all(size, target, self.log))

    def start(self):
        video = self.video.get().strip()
        if not os.path.isfile(video):
            messagebox.showwarning("Brak filmu", "Najpierw wybierz plik z filmem.")
            return
        source = self.names.get(self.source.get())  # None = automatycznie
        target = self.names[self.target.get()]
        size = QUALITY[self.quality.get()]
        speakers = 0 if self.speakers.get() == "Auto" else int(self.speakers.get())
        volume = self.volume.get() / 100
        self.bar.config(value=0)
        self.run(lambda: pipeline.process(
            video, source, target, size, speakers, volume, self.log,
            lambda x: self.events.put(("progress", x)), self.cancel))

    def stop(self):
        self.cancel.set()
        self.log("Przerywam po bieżącym kroku...")


if __name__ == "__main__":
    App().mainloop()
