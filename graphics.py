import pyvista as pv
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

class Renderer:
    def __init__(self, spacing, plotter, isos, limit):
        self.spacing = spacing
        self.grid = pv.ImageData()
        self.plotter = plotter
        self.isos = isos
        self.limit = limit

        self.grid.origin = (-limit, -limit, -limit)

    def probability(self, psi):
        dx = self.spacing
        prob = np.abs(psi)**2

        self.grid.dimensions = psi.shape
        self.grid.spacing = (dx, dx, dx)

        self.grid.point_data['prob'] = prob.flatten(order='F')

        self.plotter.add_volume(
            self.grid,
            scalars='prob',
            opacity='sigmoid_5'
        )



    def add_physics(self, psi, opacity):
        dx = self.spacing
        l = self.limit
        a = np.real(psi)
        b = np.imag(psi)

        psi_abs = np.sqrt(a ** 2 + b ** 2)
        phase = np.arctan2(b, a)

        self.grid.dimensions = psi.shape
        self.grid.spacing = (dx, dx, dx)

        self.grid.point_data["phase"] = phase.flatten(order='F')

        self.grid.point_data["psi_abs"] = psi_abs.flatten(order='F')
        self.grid.point_data["phase"] = phase.flatten(order='F')

        isovalue = self.isos / 100 * np.max(psi_abs)

        self.grid.point_data["cos_phase"] = np.cos(phase).flatten(order='F')
        self.grid.point_data["sin_phase"] = np.sin(phase).flatten(order='F')

        surface = self.grid.contour(isosurfaces=[isovalue], scalars="psi_abs")

        s_cos = surface.point_data["cos_phase"]
        s_sin = surface.point_data["sin_phase"]
        surface.point_data["phase_smooth"] = np.arctan2(s_sin, s_cos)

        colors = ["#ff0000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff", "#ff0000"]
        my_cmap = LinearSegmentedColormap.from_list("mine", colors)

        self.plotter.show_grid(
            bounds=[-l, l, -l, l, -l, l],  # Фиксируем "куб" сцены
            xtitle="X", ytitle="Y", ztitle="Z",
            all_edges=True,
            fmt="%.0f"  # сетка будет снаружи объекта
        )

        self.plotter.add_mesh(
            surface,
            scalars='phase_smooth',
            cmap=my_cmap,
            clim=[-np.pi, np.pi],
            smooth_shading=False,
            preference='point',
            lighting=True,
            interpolate_before_map=False,
            opacity=opacity,
        )

        self.plotter.add_axes(xlabel="", ylabel="", zlabel="")

    def add_chemistry(self, psi, trig, opacity ):
        dx = self.spacing
        l = self.limit

        if np.imag(psi).any():
            psi_real = np.imag(psi) if trig else np.real(psi)
        else:
            psi_real = np.real(psi)

        self.grid.dimensions = psi_real.shape
        self.grid.spacing = (dx, dx, dx)

        self.grid.point_data["psi_real"] = -np.sqrt(1)*psi_real.flatten(order='F')

        iso_plus = self.isos/100 * np.max(self.grid.point_data["psi_real"])
        iso_minus = self.isos/100 * np.min(self.grid.point_data["psi_real"])

        surface_minus = self.grid.contour(isosurfaces=[iso_minus], scalars="psi_real")
        surface_plus = self.grid.contour(isosurfaces=[iso_plus], scalars="psi_real")

        self.plotter.show_grid(
            bounds=[-l, l, -l, l, -l, l],  # Фиксируем "куб" сцены
            xtitle="X", ytitle="Y", ztitle="Z",
            all_edges=True,
            fmt="%.0f"  # сетка будет снаружи объекта
        )

        if surface_plus.n_points:
            self.plotter.add_mesh(
                surface_plus,
                color='#ff0000',
                smooth_shading=True,
                lighting=True,
                interpolate_before_map=False,
                opacity=opacity
            )

        if surface_minus.n_points:
            self.plotter.add_mesh(
                surface_minus,
                color='00ffff',
                smooth_shading=True,
                lighting=True,
                interpolate_before_map=False,
                opacity=opacity
            )

        self.plotter.add_axes(xlabel="", ylabel="", zlabel="")

    def show_result(self):
        self.plotter.show()
