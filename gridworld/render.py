from blessed import Terminal
import time
import sys

term = Terminal()

class WorldRenderer:
    def __init__(self, cell_width=3):
        self.cell_width = cell_width  # width of each cell when printed

    def render(self, world):
        print(term.home + term.clear, end='')

        for y, row in enumerate(world.map):
            for x, value in enumerate(row):

                screen_x = x * self.cell_width
                screen_y = y

                if value > 0: # Agent
                    txt = f"{int(value):2d}"
                    color = term.green
                elif value == -1: # Objective
                    txt = " ● "
                    color = term.red
                elif value == -2: # Wall
                    txt = " █ "
                    color = term.gray
                elif value == 0: # Empty
                    txt = " · "
                    color = term.bright_black

                print(term.move_yx(screen_y, screen_x) + color(txt), end='', flush=True)

    def animate(self, world_sequence, fps=5, exit_key="q"):
        frame_delay = 1.0 / fps

        with term.fullscreen(), term.cbreak(), term.hidden_cursor():
            for world in world_sequence:

                self.render(world)
                val = term.inkey(timeout=frame_delay)

                if val.lower() == exit_key:
                    break
