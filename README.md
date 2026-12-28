# GA Procedural 3D Terrain Generator

A Python procedural terrain generator that uses a genetic algorithm to evolve 128×128 multi-octave heightmaps toward user-defined feature targets (water fraction, slope, elevation variance, and largest landmass share). Includes an interactive PyQt6 + PyVista 3D GUI and a Matplotlib 2D viewer.

<img width="1311" height="774" alt="terrainGen" src="https://github.com/user-attachments/assets/2aea1984-1446-4641-9fab-f3e01fea2fc9" />

<img width="638" height="537" alt="2dTerrain" src="https://github.com/user-attachments/assets/cdb8fb57-d92a-45ce-89db-aa9769570e52" />


## Files

- `visualization.py` — Interactive 3D GUI with biome presets and fitness target sliders
- `plot_2d.py` — 2D Matplotlib heightmap viewer
- `geneticAlgo.py` — Genetic algorithm (selection, crossover, mutation, elitism)
- `generator.py` — Multi-octave interpolated noise and heightmap generator
- `fitness.py` — Terrain metric evaluation and fitness scoring
- `Underwood_Final.pdf` — Full IEEE project report, methodology, and experimental results

## Setup & Usage

```bash
pip install numpy scipy matplotlib pyvista pyvistaqt PyQt6
```

Run the 3D GUI:
```bash
python visualization.py
```

Run the 2D heightmap plot:
```bash
python plot_2d.py
```

## Report

See [`Underwood_Final.pdf`](Underwood_Final.pdf) for the full design breakdown, parameter sweeps, and convergence results.
