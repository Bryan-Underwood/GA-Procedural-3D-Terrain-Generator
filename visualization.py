#https://docs.pyvista.org/
#https://qt.pyvista.org/
#https://doc.qt.io/qtforpython-6/gettingstarted.html#getting-started
#https://pypi.org/project/PyQt6/

#standard, 3D rendering, and Qt GUI library imports
import sys
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget
)

#import data from other files
from generator import GRID_SIZE, genHeightMap
from fitness import TARGETS
from geneticAlgo import NOISE_SEED, run_ga


#custom slider widget for float values since QSlider only supports integers
class FloatSlider(QWidget):
    def __init__(self, low, high, step, decimals, initial):
        super().__init__()                                      #initialize base QWidget

        #store float bounds, step increment, and display precision
        self.low = low
        self.step = step
        self.decimals = decimals

        steps = int(round((high - low) / step))                #convert float range into integer ticks
        self.slider = QSlider(Qt.Orientation.Horizontal)        #create horizontal integer slider
        self.slider.setRange(0, steps)                         #set slider tick bounds from 0 to max steps

        self.label = QLabel()                                   #readout next to slider showing current value
        self.label.setFixedWidth(44)                            #lock label width so slider does not shift as digits change
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)  #right-align and vertically center text

        layout = QHBoxLayout(self)                             #arrange slider and value label side by side
        layout.setContentsMargins(0, 0, 0, 0)                   #remove default outer padding around the widget
        layout.addWidget(self.slider, stretch=1)                #let slider expand to fill remaining horizontal space
        layout.addWidget(self.label)                           #place numeric readout to the right of the slider

        self.slider.valueChanged.connect(self._update_label)    #refresh label whenever slider handle moves
        self.setValue(initial)                                  #initialize slider and label to starting value

    #update the text label to match the current float value
    def _update_label(self):
        self.label.setText(f"{self.value():.{self.decimals}f}") #format current float with fixed decimal places

    #convert integer slider position back into a rounded float
    def value(self):
        return round(self.low + self.slider.value() * self.step, self.decimals)  #map tick index back to float value

    #move slider to the tick closest to the given float
    def setValue(self, val):
        pos = int(round((val - self.low) / self.step))         #convert float value into nearest integer tick
        self.slider.setValue(pos)                               #move slider handle to that tick
        self._update_label()                                    #force label update even if tick position stayed the same


#main application window with controls on the left and 3D terrain on the right
class TerrainDemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()                                      #initialize base QMainWindow
        self.setWindowTitle("Procedural Terrain Generator")     #set text in the window title bar
        self.resize(1320, 800)                                  #set starting window width and height in pixels
        self.height_scale = 25.0                               #vertical stretch factor for 3D terrain height

        self._init_ui()                                         #build sidebar widgets and 3D viewport
        self.run_evolution()                                    #run once on startup so a terrain loads immediately

    #build sidebar controls and 3D viewport layout
    def _init_ui(self):
        central = QWidget()                                   #create root container widget for the window
        self.setCentralWidget(central)                         #attach root container to QMainWindow
        main_layout = QHBoxLayout(central)                      #split window horizontally into sidebar and viewport

        #left sidebar container and vertical layout
        sidebar = QWidget()                                     #container holding all left-side controls
        sidebar.setFixedWidth(340)                              #lock sidebar width so viewport gets remaining space
        side_layout = QVBoxLayout(sidebar)                     #stack control boxes vertically
        side_layout.setContentsMargins(6, 6, 6, 6)              #add small outer padding around sidebar
        side_layout.setSpacing(8)                              #set vertical gap between control boxes

        #one-click terrain presets section
        preset_box = QGroupBox("Quick Presets")                 #bordered box for preset buttons
        preset_layout = QGridLayout(preset_box)                 #grid layout to arrange preset buttons in rows and columns

        #target metric dictionaries for each preset terrain type
        presets = {
            "Plains":        {"water": 0.05, "slope": 0.012, "variance": 0.025, "landmass": 0.95},
            "Rolling Hills": {"water": 0.20, "slope": 0.020, "variance": 0.045, "landmass": 0.85},
            "Mountains":     {"water": 0.20, "slope": 0.040, "variance": 0.060, "landmass": 0.85},
            "Archipelago":   {"water": 0.60, "slope": 0.035, "variance": 0.040, "landmass": 0.20},
            "Pure Ocean":    {"water": 0.95, "slope": 0.012, "variance": 0.025, "landmass": 0.80}
        }
        for idx, (name, values) in enumerate(presets.items()):  #loop through presets to create one button each
            btn = QPushButton(name)                             #create clickable button labeled with preset name
            btn.clicked.connect(lambda _, v=values: self._apply_preset(v)) #bind each button to its preset dict
            preset_layout.addWidget(btn, idx // 3, idx % 3)                 #arrange buttons in a 3-column grid
            
        side_layout.addWidget(preset_box)                       #add presets section to sidebar

        #fitness target sliders section
        target_box = QGroupBox("Fitness Targets")               #bordered box for target metric sliders
        target_form = QFormLayout(target_box)                  #two-column label and slider form layout

        #slider configuration tuples: (dict key, label text, min, max, step, decimals)
        target_specs = [
            ("water",    "Water",    0.05,  1.00,  0.05,  2),
            ("slope",    "Slope",    0.008, 0.060, 0.001, 3),
            ("variance", "Variance", 0.015, 0.120, 0.005, 3),
            ("landmass", "Landmass", 0.15,  1.00,  0.05,  2),
        ]

        self.target_inputs = {}                                 #store slider widgets by metric key for reading later
        for key, label, low, high, step, decimals in target_specs:          #build one FloatSlider per fitness metric
            slider = FloatSlider(low, high, step, decimals, TARGETS[key])   #initialize slider to default target value
            target_form.addRow(f"{label}:", slider)             #add label and slider row to form
            self.target_inputs[key] = slider                    #save reference to slider

        side_layout.addWidget(target_box)                       #add fitness targets section to sidebar

        self.run_btn = QPushButton("Run Genetic Algorithm")     #button to trigger a new GA run
        self.run_btn.clicked.connect(self.run_evolution)        #connect button click to run_evolution method
        side_layout.addWidget(self.run_btn)                    #add run button to sidebar
        side_layout.addStretch()                              #push sidebar widgets to the top

        #right fixed 3D viewport
        self.plotter = QtInteractor(self)                       #embed PyVista 3D rendering widget inside Qt
        self.plotter.set_background("#1e1e1e")                  #set dark gray viewport background
        self.plotter.disable()                                  #lock camera so mouse and keyboard cannot move view

        main_layout.addWidget(sidebar)                          #place sidebar on the left side of the window
        main_layout.addWidget(self.plotter.interactor, stretch=1)  #place 3D viewport on the right and let it expand

    #set all target sliders to the selected preset values
    def _apply_preset(self, values):
        for key, val in values.items():                         #loop through each metric in the preset
            self.target_inputs[key].setValue(val)               #move matching slider to preset value

    #read current slider values into a targets dictionary
    def _read_targets(self):
        return {k: slider.value() for k, slider in self.target_inputs.items()}  #collect all slider values into a dict

    #run the genetic algorithm using current slider targets and render the best terrain
    def run_evolution(self):
        self.run_btn.setEnabled(False)                         #disable button while GA is running
        self.run_btn.setText("Running GA...")                   #show status message on button
        QApplication.processEvents()                           #force UI to redraw button text before GA starts

        targets = self._read_targets()                         #read target metrics from sliders
        best_genome, _, _ = run_ga(targets=targets)             #run GA with default settings and current targets

        heights = genHeightMap(best_genome, seed=NOISE_SEED)    #rebuild heightmap from winning genome
        self._render_terrain(heights, best_genome)              #render 3D terrain mesh and water plane

        self.run_btn.setText("Run Genetic Algorithm")           #restore default button text
        self.run_btn.setEnabled(True)                          #re-enable button for the next run

    #build and render the 3D terrain mesh and water plane
    def _render_terrain(self, heights, genome):
        sea_level = float(genome["sea_level"])                  #extract water height threshold from winning genome

        self.plotter.clear_actors()                             #clear old meshes so lighting normals rebuild cleanly

        coords = np.arange(GRID_SIZE, dtype=np.float32)         #1D array of grid indices from 0 to GRID_SIZE - 1
        xx, yy = np.meshgrid(coords, coords)                   #2D X and Y coordinate grids for each vertex
        scaled_z = (heights * self.height_scale).astype(np.float32)  #scale normalized heights into 3D world units

        grid = pv.StructuredGrid(xx, yy, scaled_z)              #build 3D surface grid from x, y, and scaled heights
        grid["elevation"] = scaled_z.ravel(order="F")           #attach flattened heights in Fortran order for color map

        #render terrain mesh with smooth shading and terrain elevation colormap
        self.plotter.add_mesh(
            grid,
            scalars="elevation",
            cmap="terrain",
            smooth_shading=True,
            clim=[0.0, self.height_scale],
            show_scalar_bar=False,
        )

        #build flat horizontal plane spanning the full map at scaled sea level
        water_plane = pv.Plane(
            center=((GRID_SIZE - 1) / 2.0, (GRID_SIZE - 1) / 2.0, sea_level * self.height_scale),
            direction=(0, 0, 1),
            i_size=GRID_SIZE - 1,
            j_size=GRID_SIZE - 1,
        )
        self.plotter.add_mesh(water_plane, color="#1e90ff", opacity=0.45)  #draw water plane as semi-transparent blue

        #fixed elevated 3/4 camera angle framing the full map
        center_xy = (GRID_SIZE - 1) / 2.0                       #horizontal center of the terrain grid
        center_z = self.height_scale * 0.35                     #vertical look-at height slightly above base

        #set camera position, focal point, and world up vector
        self.plotter.camera_position = [
            (center_xy - 210.0, center_xy - 210.0, center_z + 185.0),
            (center_xy, center_xy, center_z),
            (0.0, 0.0, 1.0),
        ]
        self.plotter.reset_camera_clipping_range()              #recalculate near/far clip planes so mesh never clips
        self.plotter.render()                                   #redraw 3D viewport with updated scene

    #shut down pyvista plotter cleanly when window closes
    def closeEvent(self, event):
        self.plotter.close()                                    #release PyVista/VTK rendering resources
        super().closeEvent(event)                               #pass close event to QMainWindow to finish closing


#entry point when running this script directly
if __name__ == "__main__":
    app = QApplication(sys.argv)             #create Qt application instance
    window = TerrainDemoWindow()             #instantiate main application window
    window.show()                            #display window on screen
    sys.exit(app.exec())                     #start Qt event loop and exit cleanly on close