import tkinter as tk
from tkinter import ttk
from tkinter import filedialog
import subprocess
import threading

class SnakeGUI:
    def __init__(self, master):
        self.master = master
        master.title("Snake RL Trainer")

        # Training Parameters
        self.episodes_label = ttk.Label(master, text="Episodes:")
        self.episodes_label.grid(row=0, column=0, padx=5, pady=5)
        self.episodes_entry = ttk.Entry(master)
        self.episodes_entry.insert(0, "1000")
        self.episodes_entry.grid(row=0, column=1, padx=5, pady=5)

        self.q_table_filename_label = ttk.Label(master, text="Q-Table Filename:")
        self.q_table_filename_label.grid(row=1, column=0, padx=5, pady=5)
        self.q_table_filename_entry = ttk.Entry(master)
        self.q_table_filename_entry.insert(0, "q_table.npy")
        self.q_table_filename_entry.grid(row=1, column=1, padx=5, pady=5)

        # Buttons
        self.train_button = ttk.Button(master, text="Train", command=self.train_model)
        self.train_button.grid(row=2, column=0, padx=5, pady=5)

        self.play_button = ttk.Button(master, text="Play", command=self.play_game)
        self.play_button.grid(row=2, column=1, padx=5, pady=5)

        self.load_button = ttk.Button(master, text="Load Q-Table", command=self.load_q_table)
        self.load_button.grid(row=3, column=0, padx=5, pady=5)

        self.save_button = ttk.Button(master, text="Save Q-Table", command=self.save_q_table)
        self.save_button.grid(row=3, column=1, padx=5, pady=5)

    def train_model(self):
        episodes = int(self.episodes_entry.get())
        filename = self.q_table_filename_entry.get()

        # Run training in a separate thread to prevent GUI from freezing
        threading.Thread(target=subprocess.run, args=[
            "python", "train.py", str(episodes), filename
        ]).start()

    def play_game(self):
        filename = self.q_table_filename_entry.get()
        subprocess.run(["python", "play.py", filename])

    def load_q_table(self):
        filename = filedialog.askopenfilename(initialdir=".", title="Select Q-Table File", filetypes=(("Numpy Files", "*.npy"), ("all files", "*.*")))
        if filename:
            self.q_table_filename_entry.delete(0, tk.END)
            self.q_table_filename_entry.insert(0, filename)

    def save_q_table(self):
        filename = filedialog.asksaveasfilename(initialdir=".", title="Save Q-Table", filetypes=(("Numpy Files", "*.npy"), ("all files", "*.*")))
        if filename:
            self.q_table_filename_entry.delete(0, tk.END)
            self.q_table_filename_entry.insert(0, filename)

root = tk.Tk()
gui = SnakeGUI(root)
root.mainloop()